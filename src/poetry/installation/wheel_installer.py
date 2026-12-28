from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
import threading

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from installer import install
from installer.destinations import SchemeDictionaryDestination
from installer.sources import WheelFile
from installer.sources import _WheelFileValidationError

from poetry.__version__ import __version__
from poetry.utils._compat import WINDOWS
from poetry.utils.filesystem import LinkMode


if TYPE_CHECKING:
    from collections.abc import Collection
    from typing import BinaryIO

    from installer.records import RecordEntry
    from installer.scripts import LauncherKind
    from installer.utils import Scheme

    from poetry.installation.unpacked_wheel_store import UnpackedWheelStore
    from poetry.utils.env import Env


logger = logging.getLogger(__name__)

# Several wheels may contain the same file (e.g. the __init__.py of a
# pkgutil-style namespace package). Since wheels are installed in parallel,
# two threads may write such a file at the same time, which results in a file
# with interleaved contents. Therefore, each file is written under a lock
# that is specific to its path.
_file_locks: WeakValueDictionary[str, threading.Lock] = WeakValueDictionary()
_file_locks_lock = threading.Lock()


def _file_lock(path: str) -> threading.Lock:
    key = os.path.normcase(path)
    with _file_locks_lock:
        lock = _file_locks.get(key)
        if lock is None:
            lock = _file_locks[key] = threading.Lock()

    return lock


class WheelDestination(SchemeDictionaryDestination):
    def __init__(
        self,
        scheme_dict: dict[str, str],
        interpreter: str,
        script_kind: LauncherKind,
        bytecode_optimization_levels: Collection[int] = (),
        link_mode: LinkMode = LinkMode.COPY,
        store: UnpackedWheelStore | None = None,
        store_key: str | None = None,
    ) -> None:
        super().__init__(
            scheme_dict,
            interpreter=interpreter,
            script_kind=script_kind,
            bytecode_optimization_levels=bytecode_optimization_levels,
        )
        self._link_mode = link_mode
        self._store = store
        self._store_key = store_key

    @cached_property
    def _abspath_scheme_cache(self) -> dict[Scheme, str]:
        return {}

    @cached_property
    def _realpath_scheme_cache(self) -> dict[Scheme, str]:
        return {}

    def _abspath_scheme_dir(self, scheme: Scheme) -> str:
        # The scheme directory is fixed per destination, so normalize it once
        # and cache it instead of recomputing os.path.abspath() for every
        # written file.
        cache = self._abspath_scheme_cache
        target_dir = cache.get(scheme)
        if target_dir is None:
            target_dir = cache[scheme] = os.path.abspath(self.scheme_dict[scheme])
        return target_dir

    def _realpath_scheme_dir(self, scheme: Scheme) -> str:
        # Different schemes can point to the same directory through a symlink,
        # e.g. platlib is lib64/... and lib64 is a symlink to lib on Fedora.
        # Resolve the scheme directory once per scheme, not every file.
        cache = self._realpath_scheme_cache
        real_dir = cache.get(scheme)
        if real_dir is None:
            real_dir = cache[scheme] = os.path.realpath(self.scheme_dict[scheme])
        return real_dir

    def write_to_fs(
        self,
        scheme: Scheme,
        path: str,
        stream: BinaryIO,
        is_executable: bool,
    ) -> RecordEntry:
        from installer.records import Hash
        from installer.records import RecordEntry
        from installer.utils import copyfileobj_with_hashing
        from installer.utils import make_file_executable

        # See https://docs.python.org/3/library/zipfile.html#zipfile.Path:
        #  When handling untrusted archives,
        #  consider resolving filenames using os.path.abspath()
        #  and checking against the target directory with os.path.commonpath().
        #
        # Attention: Path.absolute() is not sufficient because it does not
        #  normalize, i.e. does not remove "..".
        #
        # We want to avoid Path.resolve() because it is significantly slower
        # than os.path.abspath()!
        #
        # We operate on plain strings and only build a Path at the end because
        # this method is called once per file in the wheel: pathlib operations
        # (especially Path.is_relative_to(), which materializes Path.parents)
        # add up to a significant overhead during installation.
        target_dir = self._abspath_scheme_dir(scheme)
        target_path_str = os.path.abspath(os.path.join(target_dir, path))

        # We do not need os.path.normcase() for this comparison
        # because both paths are built from target_dir.
        if target_path_str != target_dir and not target_path_str.startswith(
            target_dir + os.sep
        ):
            raise ValueError(
                f"Attempting to write {path} outside of the target directory\n"
                f"Target directory: {target_dir}\n"
                f"Target path: {target_path_str}"
            )

        target_path = Path(target_path_str)

        if target_path.exists():
            # Contrary to the base library we don't raise an error here since it can
            # break pkgutil-style and pkg_resource-style namespace packages.
            logger.warning(f"Installing {target_path} over existing file")

        parent_folder = target_path.parent
        if not parent_folder.exists():
            # Due to the parallel installation it can happen
            # that two threads try to create the directory.
            parent_folder.mkdir(parents=True, exist_ok=True)

        # RECORD, direct_url.json, .pth, and scripts must be unique per venv — write directly.
        force_copy = path.endswith(
            (".dist-info/RECORD", ".dist-info/direct_url.json", ".dist-info/.pth")
        ) or scheme == "scripts"

        # The lock must be the same for the same file, whichever scheme
        # (and whichever spelling of its directory) the wheel installs it to.
        lock_key = (
            self._realpath_scheme_dir(scheme) + target_path_str[len(target_dir) :]
        )
        with _file_lock(lock_key):
            if (
                self._store is not None
                and self._link_mode is not LinkMode.COPY
                and not force_copy
            ):
                assert self._store_key is not None
                return self._store.write_file(
                    store_key=self._store_key,
                    path=path,
                    stream=stream,
                    target_path=target_path,
                    link_mode=self._link_mode,
                    is_executable=is_executable,
                    hash_algorithm=self.hash_algorithm,
                )

            with target_path.open("wb") as f:
                hash_, size = copyfileobj_with_hashing(stream, f, self.hash_algorithm)

            if is_executable:
                make_file_executable(target_path)

        return RecordEntry(path, Hash(self.hash_algorithm, hash_), size)


class WheelInstaller:
    def __init__(
        self,
        env: Env,
        link_mode: LinkMode = LinkMode.COPY,
        cache_dir: Path | None = None,
    ) -> None:
        self._env = env
        self._link_mode = link_mode
        self._cache_dir = cache_dir

        script_kind: LauncherKind
        if not WINDOWS:
            script_kind = "posix"
        else:
            if platform.uname()[4].startswith("arm"):
                script_kind = "win-arm64" if sys.maxsize > 2**32 else "win-arm"
            else:
                script_kind = "win-amd64" if sys.maxsize > 2**32 else "win-ia32"
        self._script_kind = script_kind

        self._bytecode_optimization_levels: Collection[int] = ()
        self.invalid_wheels: dict[Path, list[str]] = {}

    def enable_bytecode_compilation(self, enable: bool = True) -> None:
        self._bytecode_optimization_levels = (-1,) if enable else ()

    def install(self, wheel: Path, content_hash: str | None = None) -> None:
        from poetry.installation.unpacked_wheel_store import UnpackedWheelStore

        store: UnpackedWheelStore | None = None
        if self._link_mode is not LinkMode.COPY and content_hash is not None:
            cache_base = self._cache_dir or (self._env.path / ".." / ".." / "cache").resolve()
            store = UnpackedWheelStore(cache_base)

            # Remove incomplete entries (missing .extracted marker).
            # Handles crash and concurrent-extraction recovery.
            if not store.is_extracted(content_hash):
                store_path = store.get_store_path(content_hash)
                if store_path.exists():
                    shutil.rmtree(store_path, ignore_errors=True)

        with WheelFile.open(wheel) as source:
            try:
                # Content validation is temporarily disabled because of
                # pypa/installer's out of memory issues with big wheels. See
                # https://github.com/python-poetry/poetry/issues/7983
                source.validate_record(validate_contents=False)
            except _WheelFileValidationError as e:
                self.invalid_wheels[wheel] = e.issues

            scheme_dict = self._env.scheme_dict.copy()
            scheme_dict["headers"] = str(
                Path(scheme_dict["include"]) / source.distribution
            )
            destination = WheelDestination(
                scheme_dict,
                interpreter=str(self._env.python),
                script_kind=self._script_kind,
                bytecode_optimization_levels=self._bytecode_optimization_levels,
                link_mode=self._link_mode,
                store=store,
                store_key=content_hash,
            )

            install(
                source=source,
                destination=destination,
                # Additional metadata that is generated by the installation tool.
                additional_metadata={
                    "INSTALLER": f"Poetry {__version__}".encode(),
                },
            )

        if store is not None and content_hash is not None:
            store.mark_extracted(content_hash)
