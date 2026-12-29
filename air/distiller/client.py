import asyncio
import json
import re
import traceback
from importlib.metadata import version
from typing import Any, Callable, Optional, TypeVar, Union, cast

import requests
import websockets
from omegaconf import OmegaConf
from pydantic import BaseModel, ValidationError

from air import BASE_URL, PostgresAPI, __version__
from air.auth.token_provider import TokenProvider
from air.distiller.exceptions import (
    AuthenticationError,
    ChatLoggingError,
    ConnectionClosedError,
    ConnectionTimeoutError,
    HistoryRetrievalError,
    ProjectCreationError,
    ProjectDownloadError,
    UserAlreadyConnectedError,
    WebSocketErrorMessageReceived,
    WebSocketReceiveError,
    WebSocketSendError,
)
from air.distiller.executor import (
    get_all_executor_agents,
    get_executor,
)
from air.types.base import CustomBaseModel
from air.types.distiller.client import (
    DistillerIncomingMessage,
    DistillerMemoryOutgoingMessage,
    DistillerMemoryRequestArgs,
    DistillerMemoryRequestType,
    DistillerMessageRequestArgs,
    DistillerMessageRequestType,
    DistillerOutgoingMessage,
    DistillerPongMessage,
)
from air.utils import async_input, async_print, get_base_headers, get_base_headers_async

logger = __import__("logging").getLogger(__name__)


def string_check(s) -> None:
    """
    Validate that the input string contains only letters, numbers, hyphens,
    and underscores.

    Parameters:
    s (str): The string to validate.

    Raises:
    ValueError: If the string contains invalid characters.
    """
    # Define the regex pattern to match only allowed characters:
    # alphabets, numbers, hyphens, and underscores
    pattern = re.compile(r"^[a-zA-Z0-9_-]+$")

    # Use the fullmatch method to check if the entire string matches the pattern
    if pattern.fullmatch(s):
        return

    # Raise ValueError if the string does not match the allowed characters
    raise ValueError(
        f"Invalid string '{s}'. The string can only contain alphabets, numbers, "
        f"hyphens ('-'), and underscores ('_')."
    )


RequestArgsType = TypeVar("RequestArgsType", bound=CustomBaseModel)


def _build_request_args(
    ModelClass: type[RequestArgsType], kwargs: dict
) -> RequestArgsType:
    """
    Validate kwargs and build a CustomBaseModel instance.

    Args:
        ModelClass: A subclass of pydantic.BaseModel.
        kwargs: Keyword arguments to validate.

    Returns:
        An instance of ModelClass.

    Raises:
        ValidationError: If required fields are missing or invalid.
    """
    expected_fields = set(ModelClass.model_fields.keys())
    extra_fields = set(kwargs.keys()) - expected_fields
    if extra_fields:
        logger.warning(
            f"Unexpected fields: {extra_fields}. Expected fields: {expected_fields}"
        )
    try:
        return ModelClass.model_validate(kwargs)
    except ValidationError as e:
        logger.error(
            f"Validation error for {ModelClass.__name__}: {e}. Expected fields: {expected_fields}"
        )
        raise


def _prepare_config_payload(
    config_path: Optional[str],
    json_config: Optional[dict | str],
    *,
    send_yaml_string: bool = False,
) -> dict:
    """
    Create {"config": ...} for validation. If send_yaml_string is True and
    config_path is provided, read the YAML file as text and send that raw string.
    Otherwise, send a JSON/dict payload.
    """
    if config_path:
        if send_yaml_string:
            with open(config_path, "r", encoding="utf-8") as f:
                yaml_str = f.read()
            return {"config": yaml_str}
        else:
            yaml_config = OmegaConf.load(config_path)
            json_cfg = cast(dict, OmegaConf.to_container(yaml_config, resolve=True))
            return {"config": json_cfg}

    if json_config is None:
        raise ValueError("Either json_config or config_path must be provided.")

    return {"config": json_config}


class AsyncDistillerClient:
    """
    Distiller SDK for AI Refinery.

    This class provides an interface for interacting with the AI Refinery's
    distiller service, allowing users to create projects, download configurations,
    and run distiller sessions.
    """

    # Define API endpoints for various operations
    run_suffix = "distiller/run"
    create_suffix = "distiller/create"
    download_suffix = "distiller/download"
    reset_suffix = "distiller/reset"
    config_validate_suffix = "distiller/config/validate"
    max_size_ws_recv = 167772160
    ping_interval = 10

    def __init__(
        self,
        api_key: str | TokenProvider,
        *,
        base_url: str = BASE_URL,
        default_headers: dict[str, str] | None = None,
        **kwargs,
    ) -> None:
        """
        Initialize the AsyncDistillerClient with authentication details.

        Args:
            api_key (str | TokenProvider): Credential that will be placed in the
                ``Authorization`` header of every request.
                * **str** – a raw bearer token / API key.
               * **TokenProvider** – an object whose ``token()`` (and
                  ``token_async()``) method returns a valid bearer token.  The
                  client calls the provider automatically before each request.

            base_url (str, optional): Base URL for the API. Defaults to "".
            default_headers (dict[str, str] | None, optional): Headers merged into
                every outbound request. Distiller-owned headers (e.g.
                ``airefinery_account``) always take precedence.
        """
        super().__init__()

        self.default_headers: dict[str, str] = default_headers or {}

        # Use the provided base URL or the default one
        self.base_url = base_url
        self.api_key = api_key

        self.account = self.validate_api_key(api_key)
        if not self.account:
            raise AuthenticationError("Failed to validate API key")

        # Initialize other attributes
        self.project = None
        self.uuid = None
        self.connection = None
        self.executor_dict = None

        # Initialize background tasks
        self._ping_task = None
        self._send_task = None
        self._receive_task = None

        # Initialize message queues
        self.send_queue = None
        self.receive_queue = None

        # Initialize last ping timestamp
        self._last_ping_received = None

        # Configure queuing of PING messages
        # Default: don't queue PING
        self._queue_ping_messages = False

        # Initialize background tasks tracker
        self._wait_task_list = None

        # PII Handler potion (useful to identify & mask/unmask sensitive information)
        self.pii_handler = None

        #  To track background errors
        self._connection_fail_exception: Optional[Exception] = None

    def validate_api_key(self, api_key: str | TokenProvider):
        """
        Sends a POST request to validate the given API key.

        Parameters:
        api_key (str): The API key to be validated.

        Returns:
        response (requests.Response): The response object from the server.
        """
        headers = get_base_headers(api_key)

        try:
            response = requests.post(
                f"{self.base_url}/authentication/validate", headers=headers
            )
            response.raise_for_status()  # Raise an error for bad responses
            response_json = response.json()
            organization_id = response_json.get("organization_id")

            return organization_id
        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            return None

    def create_project(
        self,
        *,
        project: str,
        config_path: Optional[str] = None,
        json_config: Optional[dict] = None,
    ) -> bool:
        """
        Create a project based on the configuration file specified by the config path. (REST API)

        Args:
            config_path (str): Path to the configuration file.
            json_config (str): json version of the yaml config
            project (str): Name of the project to be created.

        Returns:
            bool: True if the project is successfully created, False otherwise.
        """
        print(f"Registering project '{project}' for account '{self.account}'")
        string_check(project)

        if config_path:
            # Load the YAML configuration file
            yaml_config = OmegaConf.load(config_path)
            # Resolve the YAML config into a JSON format
            json_config = cast(dict, OmegaConf.to_container(yaml_config, resolve=True))

        if not json_config:
            raise ValueError("Either json_config or config_path must be provided.")

        # Prepare the payload for the request
        payload = {
            "project": project,
            "config": json_config,
            "sdk_version": __version__,
        }

        # Prepare the headers with the API key for authentication
        headers = get_base_headers(
            self.api_key,
            extra_headers={
                **self.default_headers,
                "airefinery_account": str(self.account),
            },
        )

        # Determine the base URL
        base_url = f"{self.base_url}/{self.create_suffix}"

        # Send a POST request to create the project
        response = requests.post(base_url, headers=headers, data=json.dumps(payload))
        # Check the response status and return the result
        if response.status_code == 201:
            try:
                response_content = json.loads(response.content)
                print(
                    f"Project {project} - version {response_content['project_version']} "
                    f"has been created for {self.account}."
                )
            except json.JSONDecodeError:
                print(f"Project {project} has been created for {self.account}.")
            return True
        else:
            print("Failed to create the project.")
            print(f"Status code: {response.status_code}")
            print(f"Error Message: {str(response.content)}")
            print(response)
            raise ProjectCreationError(
                f"Failed to create project '{project}'",
                extra={
                    "status_code": response.status_code,
                    "error_message": str(response.content),
                    "project": project,
                },
            )

    def validate_config(
        self,
        *,
        config_path: Optional[str] = None,
        config: Optional[dict | str] = None,
        send_yaml_string: bool = False,
        timeout: float = 15.0,
    ) -> bool:
        """
        Validate a distiller configuration via REST API.

        Args:
            config_path: Path to a YAML file. If provided, it will be loaded.
            config: Either a YAML string or a dict (JSON) config.
            send_yaml_string: If True and config_path is provided, send raw YAML text
                             to the server; otherwise send JSON/dict.
            timeout: Request timeout in seconds.

        Returns:
            True if validation succeeded; False otherwise.
        """
        payload = _prepare_config_payload(
            config_path, config, send_yaml_string=send_yaml_string
        )

        headers = get_base_headers(
            self.api_key,
            extra_headers={
                **self.default_headers,
                "airefinery_account": str(self.account),
            },
        )

        # Ensure this matches your FastAPI route
        url = f"{self.base_url}/{self.config_validate_suffix}"

        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if resp.status_code == 200:
            # Success; body is optional for logging
            try:
                data = resp.json()
                msg = data.get("message", "")
                logger.info("Config validation succeeded: %s", msg)
            except ValueError:
                # Body isn't JSON; that's OK, since 200 indicates success
                logger.debug(
                    "Config validation returned non-JSON body; treating as success. Body=%r",
                    resp.text,
                )
            return True

        # Not successful; no structured raising yet
        try:
            err_body = resp.json()
            logger.error(
                "Config validation failed: status=%s body=%s",
                resp.status_code,
                err_body,
            )
        except ValueError:
            logger.error(
                "Config validation failed: status=%s body=%r",
                resp.status_code,
                resp.text,
            )
        return False

    def download_project(
        self,
        project: str,
        project_version: Optional[str] = None,
        sdk_version: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Download the configuration from the server for a given project. (REST API)

        Args:
            project (str): Name of the project to download the configuration for.
            project_version: Optional(str): Version number of the project to download.
        Returns:
            dict: The downloaded configuration as a JSON object, or None if the download fails.
        """
        string_check(project)

        # Prepare the payload for the request
        payload = {
            "project": project,
            "project_version": project_version,
            "sdk_version": __version__,
        }

        # Prepare the headers with the API key for authentication
        headers = get_base_headers(
            self.api_key,
            extra_headers={
                **self.default_headers,
                "airefinery_account": str(self.account),
            },
        )

        # Determine the base URL
        base_url = f"{self.base_url}/{self.download_suffix}"

        # Send a POST request to download the project configuration
        response = requests.post(base_url, headers=headers, data=json.dumps(payload))

        # Return the JSON configuration if the request is successful
        if response.status_code == 200:
            return json.loads(response.text)
        else:
            print("Failed to download the config")
            raise ProjectDownloadError(
                f"Failed to download config for project '{project}'",
                extra={
                    "status_code": response.status_code,
                    "project": project,
                    "project_version": project_version,
                },
            )

    async def _send_loop(self):
        """
        The send loop task will run forever until the task is cancelled. It will
        get the message from the queue and send it back to the server.
        """
        try:
            assert self.send_queue is not None
            assert self.connection is not None
            while True:
                message = await self.send_queue.get()
                if message is None:
                    break  # Exit the loop if None is received
                await self.connection.send(message.model_dump_json())
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"Send loop error: {e}")
            raise WebSocketSendError(f"Error in send loop: {e}", cause=e)

    async def _process_message_hook(self, msg: dict) -> None:
        """
        Hook for subclasses to process messages before queuing.
        Override in subclasses.
        """

    async def _receive_loop(self):
        """
        The receive loop task will run forever until the task is cancelled. It will
        get the message from the server and add it to the receive queue
        """
        try:
            assert self.connection is not None
            assert self.receive_queue
            while True:
                message = await self.connection.recv()
                try:
                    msg = json.loads(message)
                except:
                    print(f"Receive non json object {message}")
                    logger.warning(f"Skipping non-JSON message: {message}")
                    continue
                if msg.get("type", None) == "error":
                    error_message = ""

                    # Try reading the error message from error_detail
                    error_detail = msg.get("error_detail")
                    if isinstance(error_detail, dict):
                        error_message = error_detail.get("message", "")

                    # Fallback to "error"
                    if not error_message:
                        error_message = msg.get("error", "")
                    raise WebSocketErrorMessageReceived(error_message)
                if msg.get("type", None) == "PING":
                    await self.send(DistillerPongMessage())
                    self._last_ping_received = asyncio.get_event_loop().time()
                    if not self._queue_ping_messages:
                        continue

                # Allow subclasses to process messages differently
                await self._process_message_hook(msg)

                msg = DistillerIncomingMessage.model_validate(msg)
                msg = await asyncio.to_thread(self.unmask_pii_if_needed, msg)

                await self.receive_queue.put(msg)

        except asyncio.CancelledError:
            pass
        except WebSocketErrorMessageReceived as e:
            self._connection_fail_exception = e

            if self.receive_queue:
                await self.receive_queue.put(e)

        except websockets.exceptions.ConnectionClosedOK:
            if self.receive_queue:
                await self.receive_queue.put(
                    ConnectionClosedError(
                        "Connection closed gracefully by server/client"
                    )
                )

        except websockets.exceptions.ConnectionClosedError as e:
            # Connection closed with an error (e.g. protocol error)

            # 1. Check for User Already Connected
            if e.code == 1011 and "User is already connected" in str(e.reason):
                specific_error = UserAlreadyConnectedError(
                    "User is already connected. Please disconnect the other session first.",
                    extra={"close_code": e.code, "reason": e.reason},
                )
                self._connection_fail_exception = specific_error
                if self.receive_queue:
                    await self.receive_queue.put(specific_error)
                return

            # 2. Check for Server-Side Timeout (Fix for your issue)
            # Matches "Connection timeout (Idle for X minutes)"
            if "Connection timeout" in str(e.reason):
                specific_error = ConnectionTimeoutError(
                    f"Session disconnected: {e.reason}",
                    extra={"close_code": e.code, "reason": e.reason},
                )
                self._connection_fail_exception = specific_error
                if self.receive_queue:
                    await self.receive_queue.put(specific_error)
                return

            # 3. Default handling for other closed errors
            # Set the fail exception so _interactive_helper knows the real cause
            self._connection_fail_exception = e

            print(f"Connection closed with error in receive loop: {e}")
            if self.receive_queue:
                await self.receive_queue.put(e)

        except Exception as e:
            print(f"Receive loop error: {e}")
            raise WebSocketReceiveError(f"Error in receive loop: {e}", cause=e)

    async def _ping_monitor(self):
        """
        The ping monitor task will run forever until the task is cancelled. It will
        check if the client has received a heart beat from the server. If not,
        it will close the websocket connection and break.
        """
        assert self._last_ping_received, "last ping received cannot be None"
        try:
            while True:
                await asyncio.sleep(self.ping_interval)
                # Check if we already have a specific failure (e.g., UserAlreadyConnected).
                # If so, stop monitoring; we don't want to raise a generic TimeoutError
                # and mask the real root cause.
                if self._connection_fail_exception:
                    raise self._connection_fail_exception

                now = asyncio.get_event_loop().time()
                if now - self._last_ping_received > 100 * self.ping_interval:
                    print("Ping monitor: No PING received in the last interval.")
                    # Capture the specific error
                    self._connection_fail_exception = ConnectionTimeoutError(
                        "Connection timeout: No PING received from server",
                        extra={
                            "ping_interval": self.ping_interval,
                            "last_ping": self._last_ping_received,
                        },
                    )

                    # Poison the queue so any hanging recv() wakes up immediately
                    if self.receive_queue:
                        await self.receive_queue.put(self._connection_fail_exception)

                    # Raise the exception to fail the task
                    raise self._connection_fail_exception

        except asyncio.CancelledError:
            pass

        # Explicitly catch ConnectionTimeoutError and re-raise it
        # so it doesn't get swallowed by the generic Exception handler below.
        except ConnectionTimeoutError:
            raise

        except UserAlreadyConnectedError:
            raise

        except Exception as e:
            # Catch unexpected errors in the monitor itself
            print(f"Ping monitor crashed: {e}")

    def mask_payload_if_needed(
        self, payload: DistillerOutgoingMessage
    ) -> DistillerOutgoingMessage:
        """
        Mask PII in payload if protection is enabled and payload contains a query.

        Args:
            payload: The payload to potentially mask

        Returns:
            The payload with PII masked if applicable
        """

        if not isinstance(payload.request_args, DistillerMessageRequestArgs):
            return payload

        if (
            self.pii_handler
            and self.pii_handler.is_enabled()
            and payload.request_type == DistillerMessageRequestType.QUERY
            and payload.request_args.query
        ):
            original = payload.request_args.query
            masked_query, metadata = self.pii_handler.mask_text(original)
            payload["request_args"]["query"] = masked_query

            if metadata:
                self.pii_handler.extend_metadata(metadata)

        return payload

    def unmask_pii_if_needed(
        self, msg: DistillerIncomingMessage
    ) -> DistillerIncomingMessage:
        """
        Unmask PII in message content if PII handler is enabled and content exists.

        Args:
            msg: The message dictionary to potentially unmask

        Returns:
            The message with PII unmasked if applicable
        """
        if self.pii_handler and self.pii_handler.is_enabled() and msg.content:
            original_masked = msg.content
            demasked = self.pii_handler.demask_text(
                original_masked,
                self.pii_handler.get_metadata(),
            )
            msg.content = demasked

        return msg

    async def send(
        self,
        payload: (
            DistillerOutgoingMessage
            | DistillerMemoryOutgoingMessage
            | DistillerPongMessage
        ),
    ) -> None:
        """
        Enqueue a payload to be sent over the established websocket connection.

        Args:
        payload (dict): The payload to send.
        """
        # Check for background failure
        if self._connection_fail_exception:
            raise self._connection_fail_exception

        # Apply PII masking if needed
        if isinstance(payload, DistillerOutgoingMessage):
            masked_payload = self.mask_payload_if_needed(payload)
        else:
            masked_payload = payload

        assert self.send_queue
        await self.send_queue.put(masked_payload)

    async def recv(self) -> DistillerIncomingMessage:
        """
        Dequeue a message from the receive queue.
        """
        while True:
            if self.receive_queue is None:
                raise ConnectionError("Receive queue is empty after disconnect.")

            try:
                # Get item from queue
                item = await asyncio.wait_for(self.receive_queue.get(), 0.1)

                # Check if the item is an injected Exception (like a Timeout)
                if isinstance(item, Exception):
                    raise item

                return item
            except TimeoutError:
                continue

    async def connect(
        self,
        project: str,
        uuid: str,
        project_version: Optional[str] = None,
        custom_agent_gallery: Optional[dict[str, Callable | dict]] = None,
        executor_dict: Optional[dict[str, Callable | dict]] = None,
    ) -> None:
        """
        Connect to the account/project/uuid-specific URL.

        Args:
            project (str): Name of the project.
            uuid (str): Unique identifier for the session.
            custom_agent_gallery (Optional[dict[str, Callable]], optional):
                        Custom agent handlers. Defaults to None.
        """
        string_check(project)
        string_check(uuid)

        headers = await get_base_headers_async(
            self.api_key,
            extra_headers={
                **self.default_headers,
                "airefinery_account": str(self.account),
            },
        )

        if project_version:
            # Directly load the versioned project
            self.project = f"{project}:{project_version}"
        else:
            # Load the latest project on the fly
            self.project = project
        self.uuid = uuid

        # Determine the base URL
        base_url = f"{self.base_url}/{self.run_suffix}"

        # Establish a websocket connection between the client and the server
        base_url = base_url.replace("http", "ws")
        base_url = base_url.replace("https", "wss")

        try:
            # Compare the version
            if version("websockets") >= "14.0":
                self.connection = await websockets.connect(
                    f"{base_url}/{self.account}/{self.project}/{uuid}",
                    additional_headers=headers,
                    max_size=self.max_size_ws_recv,
                    ping_interval=None,
                    ping_timeout=None,
                    open_timeout=60,  # Increase from default 10s for high-load scenarios
                )
            else:
                self.connection = await websockets.connect(
                    f"{base_url}/{self.account}/{self.project}/{uuid}",
                    extra_headers=headers,
                    max_size=self.max_size_ws_recv,
                    ping_interval=None,
                    ping_timeout=None,
                    open_timeout=60,  # Increase from default 10s for high-load scenarios
                )

            # Start background tasks after successful connection
            self._send_task = asyncio.create_task(self._send_loop())
            self._receive_task = asyncio.create_task(self._receive_loop())

            # Start the ping monitor task
            self._ping_task = asyncio.create_task(self._ping_monitor())
            self._last_ping_received = asyncio.get_event_loop().time()

            self.send_queue = asyncio.Queue()
            self.receive_queue = asyncio.Queue()

            self._wait_task_list = []

            if custom_agent_gallery is None:
                custom_agent_gallery = {}
            if executor_dict is None:
                executor_dict = {}

            if len(custom_agent_gallery) > 0:
                executor_dict = custom_agent_gallery
                print(
                    "The custom_agent_gallery argument is going to be deprecated "
                    "in future release. Please use executor_dict in the future."
                )

            # Load the latest project config for the user
            project_config_dict = self.download_project(
                project, project_version, __version__
            )
            if not project_config_dict:
                raise ProjectDownloadError(
                    f"Project configuration could not be loaded for project '{project}'",
                    extra={"project": project, "project_version": project_version},
                )

            project_config = json.loads(json.loads(project_config_dict["config"]))
            self.initialize_executor(
                project=project,
                project_config=project_config,
                project_version=project_version,
                executor_dict=executor_dict,
            )
            base_config = project_config.get("base_config", {})
            pii_config = base_config.get("pii_masking", {})
            if pii_config.get("enable", False):
                try:
                    from air.distiller.pii_handler.pii_handler import PIIHandler

                    self.pii_handler = PIIHandler()
                    self.pii_handler.enable()
                    self.pii_handler.load_runtime_overrides(project_config)
                except ImportError as e:
                    raise ImportError(
                        "PII handler dependencies are not installed. "
                        "Please install with: pip install 'airefinery-sdk[pii]' "
                        "to use PII detection and masking features."
                    ) from e

        except Exception as e:
            print(f"Failed to connect: {e}")
            # Clean up background tasks before setting connection to None
            tasks = [self._send_task, self._receive_task, self._ping_task]
            for task in tasks:
                if task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            # Clean up queues
            self.send_queue = None
            self.receive_queue = None
            # Now safe to set connection to None
            self.connection = None
            raise

    def initialize_executor(
        self,
        project: str,
        project_config: Any,
        project_version: Optional[str] = None,
        executor_dict: Optional[dict[str, Callable | dict[str, Callable]]] = None,
    ):
        """Initialize the executor based on the project config and the provided executor_dict."""
        # Default executor_dict to an empty dictionary if not provided
        if executor_dict is None:
            executor_dict = {}

        # Reset the executors
        self.executor_dict = {}

        # Walk through each utility config to ensure all the executors are properly initialized
        for u_cfg in project_config.get("utility_agents", []):
            agent_name = u_cfg["agent_name"]
            agent_class = u_cfg["agent_class"]

            # Share all tools with the tool use agent (backward compatibility)
            if agent_class == "ToolUseAgent":
                # Determine the appropriate executor_dict entry for the agent
                agent_executor = executor_dict.get(agent_name)

                if isinstance(agent_executor, Callable) or (not agent_executor):
                    # If agent_executor is a Callable (or doesn't exist),
                    # replace with a dictionary of all Callables
                    executor_dict[agent_name] = {
                        name: func
                        for name, func in executor_dict.items()
                        if isinstance(func, Callable)
                    }
                elif isinstance(agent_executor, dict):
                    # If agent_executor is already a dict, leave it unchanged
                    pass

            if agent_class in get_all_executor_agents():
                # This agent requires an executor
                # Create the executor wrapper for the agent
                self.executor_dict[agent_name] = get_executor(
                    agent_class=agent_class,
                    func=executor_dict.get(agent_name, {}),
                    send_queue=self.send_queue,
                    account=self.account,
                    project=self.project,
                    uuid=self.uuid,
                    role=agent_name,
                    utility_config=u_cfg.get("config", {}),
                )

    async def close(self) -> None:
        """
        Close the websocket connection and cancel background tasks.
        """
        if self.pii_handler:
            self.pii_handler.clear_mapping()
            self.pii_handler.clear_metadata()
        tasks = [self._send_task, self._receive_task, self._ping_task]

        for task in tasks:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Close the send queue
        if self.send_queue:
            if not self.send_queue.empty():
                await self.send_queue.put(None)
            self.send_queue = None

        # Close Wait message related tasks
        if self._wait_task_list:
            for task in self._wait_task_list:
                if task:
                    task.cancel()
                    try:
                        await asyncio.wait_for(task, timeout=1)
                    except TimeoutError:
                        print(".")
                    except asyncio.CancelledError:
                        print("cancellation error")

        # Close the connection
        if self.connection:
            try:
                await self.connection.close()
            except Exception as e:
                print(f"Failed to close connection: {e}")
            finally:
                self.connection = None
                self.project = None
                self.uuid = None
                self.executors = None
                self._wait_task_list = None
                self.receive_queue = None

    async def request(
        self,
        request_type: DistillerMemoryRequestType | DistillerMessageRequestType,
        request_args: (
            Union[DistillerMessageRequestArgs, DistillerMemoryRequestArgs] | None
        ),
        **kwargs,
    ):
        """
        Submit a request to the websocket.

        Args:
            request_type (DistillerMemoryRequestType or DistillerMessageRequestType): Type of the request.
            request_args (dict): Arguments for the request.
            **kwargs: Additional keyword arguments.
        """
        # Check if a background error occurred (like a timeout)
        if self._connection_fail_exception:
            raise self._connection_fail_exception

        assert self.project, "Project cannot be None. You should call connect first."
        assert self.uuid, "uuid cannot be None. You should call connect first."

        message_kwargs = {
            "project": self.project,
            "uuid": self.uuid,
            "request_args": request_args,
            "request_type": request_type,
            "role": "user",
        }

        try:
            outgoing_message_class, outgoing_message_args = None, None

            if request_type in DistillerMemoryRequestType:
                outgoing_message_class = DistillerMemoryOutgoingMessage
                outgoing_message_args = DistillerMemoryRequestArgs
            elif request_type in DistillerMessageRequestType:
                outgoing_message_class = DistillerOutgoingMessage
                outgoing_message_args = DistillerMessageRequestArgs

            if not outgoing_message_class or not outgoing_message_args:
                raise ValueError(
                    f"Invalid message_types: {request_type}. or message_args: {request_args}. "
                    f"Allowed types are: {tuple(item.value for item in DistillerMessageRequestType)} and "
                    f"{tuple(item.value for item in DistillerMemoryRequestType)}"
                )

            outgoing_message_args.model_validate(request_args)
            payload = outgoing_message_class(**message_kwargs)

        except Exception as e:
            raise ValueError("Failed to validate the request.") from e

        await self.send(payload)

        db_client = kwargs.get("db_client", None)

        try:
            while True:
                try:
                    msg = await self.recv()
                except ConnectionError:
                    return
                msg = DistillerIncomingMessage.model_validate(msg)
                status = msg.status
                role = msg.role

                if status == "complete":
                    break

                elif status == "wait":
                    assert self._wait_task_list is not None

                    assert self.executor_dict, "executor_dict cannot be None"
                    assert role in self.executor_dict, (
                        f"Cannot find {role} from the executor_dict: "
                        f"{self.executor_dict.keys()}"
                    )

                    assert self.send_queue

                    wait_msg_task = asyncio.create_task(
                        self.executor_dict[role](
                            request_id=msg.request_id, **msg.kwargs
                        )
                    )
                    self._wait_task_list.append(wait_msg_task)

                if status not in ["wait", "complete"]:
                    if msg.content and db_client:
                        try:
                            await self._log_chat(
                                db_client=db_client,
                                project=self.project,
                                uuid=self.uuid,
                                message=msg,
                            )
                        except ChatLoggingError as e:
                            # Log the error but don't break the streaming
                            print(f"Failed to log chat: {e}")
                    if role != "user":
                        yield msg
        except websockets.ConnectionClosedOK:
            print("Connection closed gracefully by the server")
            raise ConnectionClosedError(
                "WebSocket connection closed gracefully by server"
            )
        except websockets.ConnectionClosedError as e:
            print(f"Connection closed with error: {e}")
            raise ConnectionClosedError(
                f"WebSocket connection closed with error: {e}", cause=e
            )
        except Exception as e:
            print(traceback.format_exc())
            raise e

    async def query(self, **kwargs):
        """
        Send a query request to the websocket, with PII masked if enabled.

        Args:
            query (str): The query string.
            image (Optional[str], optional): Image to include in the query. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
            Coroutine: The request coroutine.
        """

        request_args = _build_request_args(DistillerMessageRequestArgs, kwargs)

        return self.request(
            request_type=DistillerMessageRequestType.QUERY,
            request_args=request_args,
            **kwargs,
        )

    async def retrieve_memory(self, **kwargs):
        """
        Retrieve memory from the websocket.

        Args:
            **kwargs: Additional keyword arguments.

        Returns:
            The retrieved memory.
        """

        request_args = _build_request_args(DistillerMemoryRequestArgs, kwargs)
        responses = self.request(
            request_type=DistillerMemoryRequestType.RETRIEVE,
            request_args=request_args,
            **kwargs,
        )
        content = ""

        async for response in responses:
            if response.role == "memory":
                content = response.content
        return content

    async def add_memory(self, **kwargs):
        """
        Add memory to the websocket.

        Args:
            **kwargs: Additional keyword arguments.

        Returns:
            None
        """

        request_args = _build_request_args(DistillerMemoryRequestArgs, kwargs)

        responses = self.request(
            request_type=DistillerMemoryRequestType.ADD,
            request_args=request_args,
        )
        async for _ in responses:
            pass

    async def reset_memory(self):
        """
        Reset memory in the websocket.

        Args:
            **kwargs: Additional keyword arguments.

        Returns:
            Coroutine: The request coroutine.
        """
        responses = self.request(
            request_type=DistillerMemoryRequestType.RESET,
            request_args=DistillerMemoryRequestArgs(),
        )
        async for _ in responses:
            pass

    async def retrieve_history(
        self,
        *,
        db_client: PostgresAPI,
        project: str,
        uuid: str,
        n_messages: int,
        as_string=False,
    ) -> str | list[dict]:
        """
        Retrieve chat history from the database.

        Args:
            db_client (PostgresAPI): Database client.
            project (str): Name of the project.
            uuid (str): Unique identifier for the session.
            n_messages (int): Number of messages to retrieve.
            as_string (bool, optional): Whether to return the history as a string.
                                        Defaults to False.

        Returns:
            str | list[dict]: Chat history as a string or list of dictionaries.
        """
        table_name = f"public.backend_information_{self.account}_{project}"
        query = f"""SELECT full_content
                    FROM {table_name}
                    WHERE uuid = %s
                    ORDER BY timestamp DESC
                    LIMIT %s;"""
        response, success = await db_client.execute_query(query, [uuid, n_messages])

        # If the query failed, raise an error
        if not success:
            print(
                f"Failed to retrieve past history for {self.account}_{project}_{uuid}."
            )
            raise HistoryRetrievalError(
                f"Failed to retrieve chat history",
                extra={
                    "account": self.account,
                    "project": project,
                    "uuid": uuid,
                    "n_messages": n_messages,
                },
            )
        # If the query succeeded but returned no results, return empty data
        if not response:
            return "" if as_string else []

        messages = []
        for msg_str in response:
            try:
                msg = json.loads(
                    msg_str[0]
                )  # Ensure the content is a valid JSON structure
                messages.append(msg)
            except json.JSONDecodeError as e:
                print(msg_str)
                raise e

        if as_string:
            out = ""
            for msg in reversed(messages):
                out += f"JSONSTART{json.dumps(msg)}JSONEND"
            return out
        else:
            return messages

    async def _log_chat(
        self,
        *,
        db_client: PostgresAPI,
        project: str,
        uuid: str,
        message: DistillerIncomingMessage,
    ) -> bool:
        """
        Log conversation history to a database.

        Each account + project will get its own table named
        backend_information_accountname_project_name.

        Table Schema:
        - uuid_timestamp VARCHAR: unique user ID + timestamp to trace chat response messages
        - uuid VARCHAR: user ID
        - timestamp FLOAT: unix timestamp
        - role TEXT: agent in use
        - content TEXT: agent response content
        - full_content TEXT: full communication message from the distiller service.

        Args:
            db_client (PostgresAPI): Database client.
            project (str): Name of the project.
            uuid (str): Unique identifier for the session.
            message (dict): Message to log.

        Returns:
            bool: True if logging is successful, False otherwise.

        Raises:
            ChatLoggingError: If table creation fails or message insertion fails.
                Includes extra context in the exception for debugging.
        """
        assert self.account
        account = self.account.replace("-", "_")
        table_name = f"public.backend_information_{account}_{project}"
        print(f"TABLE NAME: {table_name}")

        table_creation_query = f"""CREATE TABLE IF NOT EXISTS {table_name} (
                    uuid_timestamp VARCHAR,
                    uuid VARCHAR,
                    timestamp FLOAT,
                    role TEXT,
                    content TEXT,
                    full_content TEXT
                );"""
        _, creation_response_success = await db_client.execute_query(
            table_creation_query
        )
        if not creation_response_success:
            print(
                "Failed to create the account project table to log chat history in the database."
            )
            raise ChatLoggingError(
                "Failed to create database table for chat history",
                extra={"table_name": table_name},
            )

        insert_query = f"""INSERT INTO {table_name} (uuid_timestamp, uuid, timestamp, role, content, full_content)
                           VALUES (%s, %s, %s, %s, %s, %s);"""
        _, insertion_response_success = await db_client.execute_query(
            insert_query,
            params=[
                message.uuid_timestamp,
                uuid,
                message.timestamp,
                message.role,
                message.content,
                message.model_dump_json(),
            ],
        )
        if not insertion_response_success:
            print("Failed to upload the json output to the database.")
            raise ChatLoggingError(
                "Failed to insert chat message into database",
                extra={"table_name": table_name, "uuid": uuid, "role": message.role},
            )
        return True

    def __call__(self, **kwargs) -> "_DistillerContextManager":
        """
        Return a context manager for connecting to the Distiller server.

        Args:
            **kwargs: Additional keyword arguments.

        Returns:
            _DistillerContextManager: The context manager instance.
        """
        return self._DistillerContextManager(self, **kwargs)

    class _DistillerContextManager:
        def __init__(self, client: "AsyncDistillerClient", **kwargs):
            self.client = client
            self.kwargs = kwargs

        async def __aenter__(self):
            await self.client.connect(**self.kwargs)
            return self.client

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            await self.client.close()

    async def _interactive_helper(
        self,
        project: str,
        uuid: str,
        executor_dict: Optional[dict[str, Callable | dict[str, Callable]]] = None,
    ):
        """
        Helper function for interactive mode.

        Args:
            project (str): Name of the project.
            uuid (str):    Unique identifier for the session.
            executor_dict (dict[str, Callable], optional):
                           Custom agent handlers. Defaults to {}.
        """

        try:
            async with self(
                project=project,
                uuid=uuid,
                executor_dict=executor_dict,
            ) as dc:
                while True:
                    # 1. Create a task for user input
                    input_task = asyncio.create_task(async_input("%%% USER %%%\n"))

                    # 2. Define tasks to watch
                    # We must watch the receive_task. If the server kills the connection,
                    # this task completes immediately.
                    monitor_tasks: list[asyncio.Task[Any]] = [input_task]

                    if self._ping_task and not self._ping_task.done():
                        monitor_tasks.append(self._ping_task)

                    if self._receive_task and not self._receive_task.done():
                        monitor_tasks.append(self._receive_task)

                    # 3. Wait for the FIRST one to complete
                    done, pending = await asyncio.wait(
                        monitor_tasks, return_when=asyncio.FIRST_COMPLETED
                    )

                    # 4. Cleanup pending input task immediately if we are exiting
                    if input_task not in done:
                        input_task.cancel()
                        try:
                            await input_task
                        except asyncio.CancelledError:
                            pass

                    # 5. Check which task finished
                    # CASE A: The Ping Monitor failed
                    if self._ping_task in done:
                        exc = self._ping_task.exception()
                        if exc:
                            raise exc
                        else:
                            raise ConnectionClosedError(
                                "Connection monitor stopped unexpectedly."
                            )

                    # CASE B: The Receive Loop finished (Server disconnected us)
                    if self._receive_task in done:
                        # 1. Check if we saved a specific exception (e.g. UserAlreadyConnected)
                        if self._connection_fail_exception:
                            raise self._connection_fail_exception

                        # 2. Check if the task crashed with an exception
                        exc = self._receive_task.exception()
                        if exc:
                            raise exc

                        # 3. If it finished gracefully but we shouldn't be here
                        raise ConnectionClosedError("Server closed connection.")

                    # CASE C: The User Input finished
                    if input_task in done:
                        query = input_task.result()
                        # Proceed with normal query logic
                        responses = await dc.query(query=query)
                        async for response in responses:
                            if (not response.role) or (not response.content):
                                continue
                            await async_print()
                            await async_print(f"%%% AGENT {response.role} %%%")
                            await async_print(response.content)
                            await async_print()

        except UserAlreadyConnectedError as e:
            print(f"\n[Error] Connection refused: {e.message}")
            print("Please close the other session and try again.")
            # Re-raise to see the full stack trace and exception type
            raise
        except ConnectionTimeoutError as e:
            print(f"\n[Error] Session disconnected: {e}")
            print("Please restart the interactive session.")
            raise
        except Exception as e:
            print(f"\n[Error] An unexpected error occurred: {e}")

    def interactive(
        self,
        project: str,
        uuid: str,
        custom_agent_gallery: Optional[
            dict[str, Callable | dict[str, Callable]]
        ] = None,
        executor_dict: Optional[dict[str, Callable | dict[str, Callable]]] = None,
    ):
        """
        Enter interactive mode, allowing the user to interact with the agents through the terminal.

        Args:
            project (str): Name of the project.
            uuid (str):    Unique identifier for the session.
            custom_agent_gallery (dict[str, Callable], optional):
                           Custom agent handlers. Defaults to {}.
        """
        # Get the event loop
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:  # No event loop is running
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        if custom_agent_gallery is not None:
            executor_dict = custom_agent_gallery
            print(
                "The argument custom_agent_gallery is going to be "
                "deprecated in future releases. "
                "Please use executor_dict in the future."
            )

        # Run the asynchronous function using the event loop
        loop.run_until_complete(self._interactive_helper(project, uuid, executor_dict))
