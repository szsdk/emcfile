from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Union, cast

import h5py
import numpy as np
import numpy.typing as npt

from ._h5_accel import invalidate_cache_for_path
from ._h5_filters import ensure_filter_for
from ._html_display import html_card

__all__ = [
    "H5Path",
    "PATH_TYPE",
    "check_h5path",
    "check_remove_groups",
    "h5group",
    "write_array",
    "read_array",
    "h5path",
    "make_path",
    "write_obj_h5",
    "read_obj_h5",
    "as_hdf5_path",
    "as_path",
    "is_hdf5_path",
    "read_hdf5_object",
    "write_hdf5_object",
]

_log = logging.getLogger(__name__)


def parse_h5path(fname: str | Path) -> tuple[Path, str]:
    if not check_h5path(fname):
        raise ValueError(f"{fname} is not a valid h5path")

    fn_gn = str(fname).split("::")  # file name, group name
    if len(fn_gn) == 1:
        fn_gn.append("/")
    fn, gn = fn_gn
    gn = "/" if gn == "" else gn
    return Path(fn), gn


@contextmanager
def h5group(
    fname: str,
    *args: Any,
    add: bool = True,
    create: bool | None = None,
    **kargs: Any,
) -> Iterator[tuple[h5py.File, h5py.Group]]:
    """
    Parse a string to a tuple (fptr:h5py.File, group:h5py.Group)


    Parameters
    ----------
    fname : str
        fname = "example_file.h5" or "example_file.h5::some_group"
    add : bool
        Flag for whether create the group if it does not exsist.

    Raises
    ------
    TypeError
        If the selected HDF5 object is not a group.
    """
    if create is not None:
        add = create
    fn, gn = parse_h5path(fname)
    with h5py.File(fn, *args, **kargs) as fptr:
        if (gn not in fptr) and add:
            fptr.create_group(gn)
        g = fptr[gn]
        if not isinstance(g, h5py.Group):
            raise TypeError(f"{gn} is not an HDF5 group")
        yield fptr, g


class H5Path:
    def __init__(self, fn: str | Path, gn: str):
        """
        H5Path

        Parameters
        ----------
        fn : str | Path
            The filename of the hdf5 file.
        gn : str | Path
            The group/datset name.
        """
        self.fn = Path(fn)
        self.gn = str(gn)

    @property
    def file_path(self) -> Path:
        """Path to the HDF5 file."""
        return self.fn

    @file_path.setter
    def file_path(self, value: str | Path) -> None:
        self.fn = Path(value)

    @property
    def object_path(self) -> str:
        """Internal path to an HDF5 group or dataset."""
        return self.gn

    @object_path.setter
    def object_path(self, value: str) -> None:
        self.gn = str(value)

    def __truediv__(self, a: str | Path) -> H5Path:
        rhs = PurePosixPath(a.as_posix()) if isinstance(a, Path) else PurePosixPath(a)
        return H5Path(self.fn, str(PurePosixPath(self.gn) / rhs))

    def __iter__(self) -> Iterator[Path | str]:
        yield self.fn
        yield self.gn

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, H5Path):
            return False
        return self.fn == other.fn and self.gn == other.gn

    def exists(self) -> bool:
        if not self.fn.exists():
            return False
        try:
            with h5py.File(self.fn, "r") as fp:
                if self.gn == "/":
                    return True
                return self.gn in fp
        except OSError:
            return False

    def resolve(self):
        return H5Path(self.fn.resolve(), self.gn)

    @contextmanager
    def open(self, *args: Any, **kargs: Any) -> Iterator[h5py.File]:
        with h5py.File(self.fn, *args, **kargs) as fptr:
            yield fptr

    @contextmanager
    def open_group(
        self,
        mode: str = "r",
        group_mode: str = "r",
        track_order: bool | None = None,
        *args: Any,
        **kargs: Any,
    ) -> Iterator[tuple[h5py.File, h5py.Dataset | h5py.Group]]:
        """
        group_mode : [r|a]
        """
        with h5py.File(self.fn, mode, *args, **kargs) as fptr:
            if group_mode == "r":
                pass
            elif group_mode == "a":
                if self.gn not in fptr:
                    fptr.create_group(self.gn, track_order=track_order)
            else:
                raise ValueError(group_mode)
            g = fptr[self.gn]
            if not isinstance(g, (h5py.Dataset, h5py.Group)):
                raise TypeError(f"{self.gn} is not an HDF5 group or dataset")
            yield fptr, g

    def __str__(self) -> str:
        return f"{self.fn}::{self.gn}"

    def __repr__(self) -> str:
        return f"H5Path({self.fn}, {self.gn})"

    def _repr_html_(self) -> str:
        summary = {
            "file": self.fn.name,
            "group": self.gn,
        }
        return html_card(
            "HDF5 path",
            summary,
            details={
                "type": self.__class__.__name__,
                "path": str(self.fn),
                "exists": self.exists(),
            },
        )

    @classmethod  # type: ignore
    def __get_validators__(cls):
        yield lambda v, _: h5path(v)


PATH_TYPE = str | H5Path | os.PathLike[str]


@contextmanager
def atomic_write_path(target: Path) -> Iterator[Path]:
    """Yield a temporary sibling path and atomically replace ``target`` on success."""
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        yield tmp_path
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_array(
    fname: PATH_TYPE,
    /,
    *,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[Any]:
    """
    Read an array from file. The file name (`fname`) could be a `str`, a `Path`.
    """
    f = make_path(fname)
    if not f.exists():
        raise FileNotFoundError(f)
    if isinstance(f, H5Path):
        with f.open_group("r", "r") as (_, dataptr):
            if isinstance(dataptr, h5py.Dataset):
                ensure_filter_for(dataptr)
            ans = cast(npt.NDArray[Any], dataptr[...])
            if dtype is not None:
                ans = ans.astype(dtype, copy=False)
            return ans
    elif f.suffix == ".npy":
        ans = np.load(f)
        if dtype is not None:
            ans = ans.astype(dtype, copy=False)
    elif f.suffix in [".bin", ".emc"]:
        ans = np.fromfile(f, np.float64 if dtype is None else dtype)
    else:
        raise ValueError(f"Cannot identify file({fname}) suffix.")
    return cast(npt.NDArray[Any], ans)


def write_array(
    fname: PATH_TYPE,
    arr: npt.NDArray[Any],
    /,
    *,
    overwrite: bool = False,
    compression: str | None = None,
    compression_opts: None | str | int = None,
) -> None:
    f = make_path(fname)
    if f.exists() and not overwrite:
        raise FileExistsError(f"{f} exists.")
    if isinstance(f, H5Path):
        invalidate_cache_for_path(f.fn)
        existed = f.fn.exists()
        try:
            with f.open("a") as fp:
                if f.gn in fp:
                    del fp[f.gn]
                fp.create_dataset(
                    f.gn,
                    data=arr,
                    compression=compression,
                    compression_opts=compression_opts,
                )
        except BaseException:
            if not existed:
                f.fn.unlink(missing_ok=True)
            raise
        invalidate_cache_for_path(f.fn)
        return
    else:
        if compression is not None:
            _log.warning(
                "The compression parameter is ignored. This is used only for HDF5 files."
            )  # pragma: no cover
        if compression_opts is not None:
            _log.warning(
                "The compression_opts parameter is ignored. This is used only for HDF5 files."
            )  # pragma: no cover
        if f.suffix == ".npy":
            with atomic_write_path(f) as tmp_path, tmp_path.open("wb") as fp_npy:
                np.save(fp_npy, arr)
            return
        if f.suffix in [".bin", ".emc"]:
            with atomic_write_path(f) as tmp_path:
                arr.ravel().tofile(str(tmp_path))
            return
    raise ValueError(f"Cannot identify file({fname}) suffix.")


def check_h5path(s: PATH_TYPE) -> bool:
    if isinstance(s, H5Path):
        return True
    fn_gn = str(s).split("::")  # file name, group name
    lf = len(fn_gn)
    if lf == 0 or lf > 2:
        return False
    if lf == 2:
        return True
    p = Path(fn_gn[0])
    suffix = p.suffix.lower()
    if suffix == ".h5":
        return True
    if suffix in (".parquet", ".pq"):
        return False
    try:
        with p.open("rb") as fp:
            head = fp.read(8)
        if head == b"\x89HDF\r\n\x1a\n":
            return True
        if head[:4] == b"PAR1":
            return False
    except OSError:
        pass
    return h5py.is_hdf5(fn_gn[0])


def h5path(src: PATH_TYPE, group: str | None = None) -> H5Path:
    """
    Converts a string or path-like object into an `H5Path` object.

    This function is the primary constructor for `H5Path` objects, which are
    used to represent a path to a dataset or group within an HDF5 file.

    Parameters
    ----------
    src
        The source to convert to an `H5Path`. It can be a string in the
        format "filename.h5::group/name", a `pathlib.Path` object, or an
        existing `H5Path` object.
    group
        If provided, this string will be used as the group/dataset name,
        and `src` will be treated as the filename.

    Returns
    -------
    H5Path
        An `H5Path` object representing the path to the HDF5 file and the
        internal group/dataset.

    Raises
    ------
    TypeError
        If `src` is an `H5Path` and `group` is also provided, or if `src`
        is of an unsupported type.

    Examples
    --------
    >>> from emcfile import h5path

    # Create an H5Path from a string
    >>> p = h5path("my_data.h5::/path/to/dataset")
    >>> p.fn
    PosixPath('my_data.h5')
    >>> p.gn
    '/path/to/dataset'

    # Create an H5Path from a filename and group name
    >>> p2 = h5path("my_data.h5", group="/path/to/another/dataset")
    >>> p2.gn
    '/path/to/another/dataset'
    """
    if group is not None:
        if isinstance(src, H5Path):
            raise TypeError()
        return H5Path(str(src), group)
    if isinstance(src, (Path, str)):
        return H5Path(*parse_h5path(src))
    if isinstance(src, H5Path):
        return src
    raise TypeError()


def make_path(s: PATH_TYPE) -> Path | H5Path:
    """
    Creates a `Path` or `H5Path` object from a string or path-like object.

    This function intelligently determines whether the input represents a regular
    file path or a path to an HDF5 dataset and returns the appropriate path
    object.

    Parameters
    ----------
    s
        The string or path-like object to convert.

    Returns
    -------
    Union[Path, H5Path]
        A `pathlib.Path` object if the input is a regular file path, or an
        `H5Path` object if it points to an HDF5 dataset.

    See Also
    --------
    h5path : The function used to create `H5Path` objects.

    Examples
    --------
    >>> from emcfile import make_path

    # Create a regular Path object
    >>> p = make_path("/path/to/a/file.txt")
    >>> isinstance(p, Path)
    True

    # Create an H5Path object
    >>> h5p = make_path("my_data.h5::/group/dataset")
    >>> isinstance(h5p, H5Path)
    True
    """
    if check_h5path(s):
        return h5path(s)
    return Path(cast(str, s))


def check_remove_groups(
    fp: h5py.Group | h5py.File, groups: Iterable[str], overwrite: bool
) -> None:
    attrs = fp.attrs.keys()
    for g in groups:
        if g in fp:
            if overwrite:
                del fp[g]
            else:
                raise FileExistsError(f"{g} exists")
        elif g in attrs and not overwrite:
            raise FileExistsError(f"{g} exists in attrs")


def _check_exists(
    group_name: str, fp: h5py.Group | h5py.File, overwrite: bool, verbose: bool
) -> bool:
    if group_name not in fp:
        return False
    if verbose:
        _log.info(f"{group_name} already exists.")
    if not overwrite:
        raise FileExistsError(f"{group_name} already exists.")
    return True


_T = Union[Mapping[str, "_T"], npt.NDArray[Any], str, int, float, bool, np.dtype]


def _write_single(
    group: h5py.File | h5py.Group | h5py.Dataset,
    k: str,
    v: _T,
    overwrite: bool,
    verbose: bool,
    compression: str | None,
    compression_opts: None | str | int,
) -> None:
    match v:
        case np.ndarray():
            if not isinstance(group, (h5py.File, h5py.Group)):
                raise TypeError(f"Cannot write type {type(v)} to {type(group)}")
            if _check_exists(k, group, overwrite, verbose):
                del group[k]
            group.create_dataset(
                k, data=v, compression=compression, compression_opts=compression_opts
            )
        case dict():
            if not isinstance(group, (h5py.File, h5py.Group)):
                raise TypeError(f"Cannot write type {type(v)} to {type(group)}")
            _write_group(group, k, v, overwrite, verbose, compression, compression_opts)
        case np.dtype():
            if not isinstance(group, (h5py.File, h5py.Group)):
                raise TypeError(f"Cannot write type {type(v)} to {type(group)}")
            if _check_exists(k, group, overwrite, verbose):
                del group[k]
            group[k] = v
        case _:
            group.attrs[k] = v


def _write_group(
    fp: h5py.File | h5py.Group,
    group_name: str,
    obj: _T,
    overwrite: bool,
    verbose: bool,
    compression: str | None,
    compression_opts: None | str | int,
) -> None:
    if not isinstance(obj, dict):
        raise TypeError(f"Cannot write type {type(obj)}")

    obj_dot = obj.get(".")
    if group_name == "/" or group_name.strip("/") == "":
        if obj_dot is not None:
            raise ValueError(
                "Cannot write a dataset directly at HDF5 root '/'; specify a dataset path"
            )
        has_existing = len(fp) > 0 or len(fp.attrs) > 0
        if has_existing:
            if verbose:
                _log.info("/ already exists.")
            if not overwrite:
                raise FileExistsError("/ already exists.")
            fp.clear()
            fp.attrs.clear()
        g: h5py.File | h5py.Group | h5py.Dataset = fp
    else:
        if obj_dot is not None:
            if _check_exists(group_name, fp, overwrite, verbose):
                del fp[group_name]
            fp.create_dataset(
                group_name,
                data=obj_dot,
                compression=compression,
                compression_opts=compression_opts,
            )
        else:
            if _check_exists(group_name, fp, overwrite, verbose):
                del fp[group_name]
            fp.create_group(group_name)
        raw_g = fp[group_name]
        if isinstance(raw_g, h5py.Datatype):
            raise NotImplementedError(
                "The support for h5py.Datatype is not implemented."
            )
        g = raw_g

    for k, v in obj.items():
        if k == ".":
            continue
        _write_single(g, k, v, overwrite, verbose, compression, compression_opts)


def write_obj_h5(
    fn: str | H5Path,
    obj: _T,
    overwrite: bool = False,
    verbose: bool = False,
    compression: str | None = None,
    compression_opts: None | str | int = None,
) -> None:
    """Saves a Python object to an HDF5 file.

    This function recursively traverses a Python object (typically a dictionary)
    and writes its contents to an HDF5 file. NumPy arrays are saved as
    datasets, while other data types (e.g., strings, numbers, booleans) are
    saved as attributes of the corresponding group.

    Parameters
    ----------
    fn
        The path to the HDF5 file, which can be a string or an `H5Path`
        object.
    obj
        The Python object to save.
    overwrite
        If `True`, existing groups or datasets with the same name will be
        overwritten. Defaults to `False`.
    verbose
        If `True`, prints a message when an existing group or dataset is
        overwritten. Defaults to `False`.
    compression
        The compression algorithm to use for datasets (e.g., "gzip", "lzf").
        Defaults to `None`.
    compression_opts
        The compression options, such as the compression level. Defaults to
        `None`.

    See Also
    --------
    read_obj_h5 : The corresponding function for reading an object from an
                  HDF5 file.

    Examples
    --------
    >>> import numpy as np
    >>> from emcfile import write_obj_h5, read_obj_h5

    >>> data = {
    ...     "name": "test_data",
    ...     "values": np.arange(10),
    ...     "metadata": {"version": 1, "author": "emcfile"}
    ... }

    >>> write_obj_h5("my_data.h5::/data/group", data, overwrite=True)
    >>> read_data = read_obj_h5("my_data.h5::/data/group")
    >>> np.array_equal(data["values"], read_data["values"])
    True
    """
    f = h5path(fn)
    invalidate_cache_for_path(f.fn)
    existed = f.fn.exists()
    try:
        with f.open("a") as fp:
            _write_group(
                fp, f.gn, obj, overwrite, verbose, compression, compression_opts
            )
    except BaseException:
        if not existed:
            f.fn.unlink(missing_ok=True)
        raise
    invalidate_cache_for_path(f.fn)


def _read_group(
    g: h5py.File | h5py.Group | h5py.Dataset | h5py.Datatype,
) -> dict[str, _T]:
    ans = dict()
    for k, v in g.attrs.items():
        ans[k] = v
    match g:
        case h5py.Group() | h5py.File():
            for k in g.keys():
                ans[k] = _read_group(g[k])
        case h5py.Dataset():
            ans["."] = g[...]
        case h5py.Datatype():
            ans["."] = g.dtype
    if len(ans) == 1 and ("." in ans):
        return ans["."]
    return ans


def read_obj_h5(fn: str | H5Path) -> dict[str, Any]:
    """
    Reads a Python object from an HDF5 file.

    This function is the inverse of `write_obj_h5`. It reads an HDF5 group
    and reconstructs the original Python object, loading datasets into NumPy
    arrays and attributes into the corresponding dictionary fields.

    Parameters
    ----------
    fn
        The path to the HDF5 file, which can be a string or an `H5Path`
        object.

    Returns
    -------
    dict[str, Any]
        The Python object reconstructed from the HDF5 file.

    See Also
    --------
    write_obj_h5 : The corresponding function for writing an object to an
                   HDF5 file.

    Examples
    --------
    >>> import numpy as np
    >>> from emcfile import write_obj_h5, read_obj_h5

    >>> data = {
    ...     "name": "test_data",
    ...     "values": np.arange(10),
    ...     "metadata": {"version": 1, "author": "emcfile"}
    ... }

    >>> write_obj_h5("my_data.h5::/data/group", data, overwrite=True)
    >>> read_data = read_obj_h5("my_data.h5::/data/group")
    >>> np.array_equal(data["values"], read_data["values"])
    True
    """
    f = h5path(fn)
    with f.open_group() as (_, gp):
        return _read_group(gp)


def is_hdf5_path(path: PATH_TYPE) -> bool:
    """Return whether ``path`` identifies an HDF5 file or object."""
    return check_h5path(path)


def as_hdf5_path(path: PATH_TYPE, object_path: str | None = None) -> H5Path:
    """Convert a path-like value to :class:`H5Path`."""
    return h5path(path, object_path)


def as_path(path: PATH_TYPE) -> Path | H5Path:
    """Convert a path-like value to either :class:`Path` or :class:`H5Path`."""
    return make_path(path)


def write_hdf5_object(
    path: str | H5Path,
    obj: _T,
    overwrite: bool = False,
    verbose: bool = False,
    compression: str | None = None,
    compression_opts: None | str | int = None,
) -> None:
    """Write a nested Python object to HDF5."""
    write_obj_h5(path, obj, overwrite, verbose, compression, compression_opts)


def read_hdf5_object(path: str | H5Path) -> dict[str, Any]:
    """Read a nested Python object from HDF5."""
    return read_obj_h5(path)
