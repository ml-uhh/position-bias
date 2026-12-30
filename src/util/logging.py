"""Structured console and file logging utility built on structlog."""

import logging
import os
from pathlib import Path
import sys
from typing import Any, ClassVar, Literal, assert_never

import pydantic
import structlog

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormat = Literal["console", "json", "logfmt", "keyvalue"]


class LoggingConfig(pydantic.BaseModel):
    """Configuration for structured console and file logging."""

    log_file_path: Path | None = pydantic.Field(
        default=None,
        description="Optional path to the structured log file written on the main process.",
    )
    file_log_level: LogLevel = pydantic.Field(
        default="DEBUG",
        description="Minimum log level written to the log file.",
    )
    console_log_level: LogLevel = pydantic.Field(
        default="INFO",
        description="Minimum log level written to standard output.",
    )
    file_mode: Literal["w", "a"] = pydantic.Field(
        default="w",
        description="File open mode for the log file ('w' to overwrite, 'a' to append).",
    )
    console_colors: bool = pydantic.Field(
        default=True,
        description="Whether to enable ANSI colors in console log output.",
    )
    log_format: LogFormat = pydantic.Field(
        default="console",
        description="Structured log renderer format.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class LoggerWrapper:
    """Class-level structlog wrapper providing consistent console and file logging."""

    _initialized: ClassVar[bool] = False
    _is_main_process: ClassVar[bool] = True
    _log: ClassVar[structlog.stdlib.BoundLogger | None] = None
    _handlers: ClassVar[list[logging.Handler]] = []

    def __init__(self) -> None:
        """Prevent instantiation of LoggerWrapper."""
        raise TypeError(
            "LoggerWrapper cannot be instantiated; call LoggerWrapper class methods directly."
        )

    @staticmethod
    def _set_process_id(
        _logger: Any,  # noqa: ANN401
        _method_name: str,
        event_dict: structlog.types.EventDict,
    ) -> structlog.types.EventDict:
        """Attach the current operating system process identifier to each log event."""
        event_dict["process_id"] = os.getpid()
        return event_dict

    @classmethod
    def _build_formatter(
        cls,
        log_format: LogFormat,
        *,
        colors: bool,
    ) -> structlog.stdlib.ProcessorFormatter:
        """Build a structlog formatter matching `log_format` and ANSI color preference."""
        remove_meta = structlog.stdlib.ProcessorFormatter.remove_processors_meta
        match log_format:
            case "console":
                processors: list[structlog.types.Processor] = [
                    remove_meta,
                    structlog.dev.ConsoleRenderer(colors=colors),
                ]
            case "json":
                processors = [
                    remove_meta,
                    structlog.processors.dict_tracebacks,
                    structlog.processors.JSONRenderer(),
                ]
            case "logfmt":
                processors = [
                    remove_meta,
                    structlog.processors.format_exc_info,
                    structlog.processors.LogfmtRenderer(),
                ]
            case "keyvalue":
                processors = [
                    remove_meta,
                    structlog.processors.format_exc_info,
                    structlog.processors.KeyValueRenderer(),
                ]
            case _ as unreachable:
                assert_never(unreachable)
        return structlog.stdlib.ProcessorFormatter(processors=processors)

    @classmethod
    def initialize(
        cls,
        config: LoggingConfig,
        *,
        is_main_process: bool,
    ) -> None:
        """
        Configure structured stdout and optional file handlers from `config`.

        Args:
            config: Declarative logging configuration.
            is_main_process: Whether the current process emits main-process logs and opens the log file.

        """
        if cls._initialized:
            if cls._log is not None and cls._is_main_process:
                cls._log.warning("Logger has already been initialized")
            return

        cls._initialized = True
        cls._is_main_process = is_main_process
        cls._handlers = []

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, config.console_log_level))
        console_handler.setFormatter(
            cls._build_formatter(config.log_format, colors=config.console_colors),
        )
        root_logger.addHandler(console_handler)
        cls._handlers.append(console_handler)

        if is_main_process and config.log_file_path is not None:
            log_dir = config.log_file_path.parent
            if log_dir != Path():
                log_dir.mkdir(parents=True, exist_ok=True)

            file_handler = logging.FileHandler(
                config.log_file_path,
                mode=config.file_mode,
                encoding="utf-8",
            )
            file_handler.setLevel(getattr(logging, config.file_log_level))
            file_handler.setFormatter(
                cls._build_formatter(config.log_format, colors=False),
            )
            root_logger.addHandler(file_handler)
            cls._handlers.append(file_handler)

        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="ISO"),
                structlog.processors.add_log_level,
                cls._set_process_id,
                structlog.processors.CallsiteParameterAdder(
                    [
                        structlog.processors.CallsiteParameter.FILENAME,
                        structlog.processors.CallsiteParameter.LINENO,
                        structlog.processors.CallsiteParameter.FUNC_NAME,
                    ],
                    additional_ignores=[cls.__module__],
                ),
                structlog.processors.StackInfoRenderer(),
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        cls._log = structlog.get_logger()

    @classmethod
    def reset(cls) -> None:
        """Detach registered handlers and return LoggerWrapper to an uninitialized state."""
        root_logger = logging.getLogger()
        for handler in cls._handlers:
            root_logger.removeHandler(handler)
            handler.close()
        cls._handlers = []
        structlog.reset_defaults()
        cls._initialized = False
        cls._is_main_process = True
        cls._log = None

    @classmethod
    def _active_logger(cls) -> Any:  # noqa: ANN401
        """Return the configured bound logger, or a default structlog logger prior to initialization."""
        if cls._initialized and cls._log is not None:
            return cls._log
        return structlog.get_logger()

    @classmethod
    def debug(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log a debug event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().debug(*args, **kwargs)

    @classmethod
    def info(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log an info event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().info(*args, **kwargs)

    @classmethod
    def warning(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log a warning event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().warning(*args, **kwargs)

    @classmethod
    def error(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log an error event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().error(*args, **kwargs)

    @classmethod
    def critical(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log a critical event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().critical(*args, **kwargs)

    @classmethod
    def exception(cls, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Log an exception event on the main process.

        Args:
            *args: Positional arguments forwarded to the bound logger.
            **kwargs: Structured keyword fields forwarded to the bound logger.

        """
        if cls._is_main_process:
            cls._active_logger().exception(*args, **kwargs)

    @classmethod
    def all_processes(cls) -> Any:  # noqa: ANN401
        """
        Return the active logger for events emitted from every process.

        Returns:
            Configured bound logger or default structlog logger prior to initialization.

        """
        return cls._active_logger()
