from collections.abc import Sequence
import dataclasses
import enum
import os
import pathlib

import h5py
import numpy as np

import cholla_utils


class DsetKind(enum.Flag):
    FIELD = enum.auto()
    PARTICLE = enum.auto()
    GRAVITY = enum.auto()

    def contains(self, dset_kind) -> bool:
        """Checks if `self` contains the specified `dset_kind`."""
        return (self & dset_kind) is dset_kind

    def is_single_kind(self) -> bool:
        """Returns true if `self` is NOT a union multiple different kinds"""
        return any(
            self is k for k in (DsetKind.FIELD, DsetKind.PARTICLE, DsetKind.GRAVITY)
        )


def infer_file_kind(path: os.PathLike) -> DsetKind:
    # this approach is based on heuristics. There may be a better way to do this...
    with h5py.File(path, "r") as f:
        kinds = []

        if "Energy" in f:
            kinds.append(DsetKind.FIELD)
        if "particle_IDs" in f:
            kinds.append(DsetKind.PARTICLE)
        if "potential" in f:
            kinds.append(DsetKind.GRAVITY)

    if len(kinds) == 0:
        raise ValueError("could not infer file kind")
    # I'm not so sure we really want to encourage files with mutiple kinds of data
    # (but we support it for now)
    out = kinds[0]
    for kind in kinds[1:]:
        out = out | kind
    return out


def load_field(snap: os.PathLike, /, field: str | Sequence[str]):
    # ugh, this is inefficient, but is currently necessary to read simulations with
    # less than 3 dimensions

    dims = cholla_utils.get_native_root_attributes(snap)["dims"]
    ndims = int(np.sum(dims > 1))

    if ndims == 3:
        return cholla_utils.load_field(snap, field)

    # assume that all fields were written to a single output file
    if isinstance(field, str):
        field_seq = [field]
    else:
        field_seq = field

    field_dict = {}
    with h5py.File(snap, "r") as f:
        for field_name in field_seq:
            tmp = np.array(f[field_name][...])
            # convert from to native bit ordering
            if np.issubdtype(tmp.dtype, np.floating):
                dtype = f"f{np.finfo(tmp.dtype).bits // 8}"
            else:
                # we probably need to be more careful in this case
                dtype = f"i{np.iinfo(tmp.dtype).bits // 8}"
            field_dict[field_name] = tmp.astype(dtype)

    if field != field_seq:
        return field_dict[field]
    return field_dict


def _reorder_particle_data(particle_data):
    # reorders particle data so that particle ids are ascending
    idx = np.argsort(particle_data["io", "particle_IDs"])
    for key, arr in particle_data.items():
        particle_data[key] = arr[idx]


@dataclasses.dataclass
class TestingDset:
    """Represents a full cholla dataset for testing purposes

    This implicitly assumes that the dataset is small enough to fit entirely within
    memory (which is reasonable for testing but not reasonable enough for
    general-purpose analysis)
    """

    path: pathlib.Path | None
    n_step: int
    particle_data: dict[tuple[str, str], np.ndarray]
    field_data: dict[tuple[str, str], np.ndarray]


def load_dset(snap: os.PathLike, *, dset_kind: DsetKind | None = None) -> TestingDset:
    """
    Loads snapshot data into a TestingDset object

    Parameters
    ----------
    snap
        The path to a concatenated data file or the data file written by rank 0.
        This data file MUST contain field or particle data. We use standard
        file naming conventions to infer paths to files holding other data
        components.
    dset_kind
        An optional argument specifying the available data that should be loaded.
        If not specified, we attempt to load all available data components.
    """
    # determine what kind of data is inside of the file
    # -> this will raise FileNotFoundError if the caller provided a bad path
    file_kind: DsetKind = infer_file_kind(snap)

    # if (dset_kind is not None) and not dset_kind.contains(file_kind):
    #     raise ValueError(
    #         f"dset_kind is specified to hold {dset_kind} data. The provided snapshot "
    #         f"path must contain a subset of that data. It holds {file_kind} data"
    #     )

    # implicit assumption: path can be perfectly encoded in a string
    snap_str = str(snap)

    # infer paths to various component files
    if (file_kind is not DsetKind.FIELD) and (file_kind is not DsetKind.PARTICLE):
        raise ValueError("the snapshot path must specify field data or particle data")
    elif (dset_kind is not None) and file_kind is dset_kind:
        if not file_kind.is_single_kind():
            raise ValueError("sanity check failed")
        comp_paths = {file_kind: snap_str}
    elif file_kind is DsetKind.FIELD:
        if snap_str.endswith(".h5.0"):
            prefix, ext = snap_str[:-5], "h5.0"
        elif snap_str.endswith(".h5"):
            prefix, ext = snap_str[:-3], "h5"
        else:
            raise ValueError("path doesn't follow conventions for field files")
        comp_paths = {
            DsetKind.FIELD: snap_str,
            DsetKind.PARTICLE: f"{prefix}_particles.{ext}",
            DsetKind.GRAVITY: f"{prefix}_gravity.{ext}",
        }
    else:  # file_kind is DsetKind.PARTICLE
        if snap_str.endswith("_particles.h5.0"):
            prefix, ext = snap_str[:-15], "h5.0"
        elif snap_str.endswith("_particles.h5"):
            prefix, ext = snap_str[:-13], "h5"
        else:
            raise ValueError("path doesn't follow conventions for particle files")
        comp_paths = {
            DsetKind.FIELD: f"{prefix}.{ext}",
            DsetKind.PARTICLE: snap_str,
            DsetKind.GRAVITY: f"{prefix}_gravity.{ext}",
        }

    # load in each kind of data
    field_data = {}
    particle_data = {}
    n_step = None
    for kind in [DsetKind.FIELD, DsetKind.PARTICLE, DsetKind.GRAVITY]:
        is_explicitly_mandated = (dset_kind is not None) and dset_kind.contains(kind)
        if (dset_kind is not None) and not is_explicitly_mandated:
            continue  # skip over the attempt to load this data
        path = comp_paths.get(kind)

        try:
            if kind is DsetKind.FIELD:
                f_list = cholla_utils.get_native_fields(path)
                field_data.update(
                    (("fluid", k), v) for k, v in load_field(path, f_list).items()
                )
                path_contains_n_step = True

            elif kind is DsetKind.PARTICLE:
                prop_pairs = cholla_utils.get_native_ptype_properties(path)
                particle_data = cholla_utils.load_particle(path, prop_pairs)
                path_contains_n_step = True

            else:  # kind is DsetKind.GRAVITY
                with h5py.File(path, "r") as f:
                    field_data.update(
                        (("grav", name), dset[...]) for name, dset in f.items()
                    )
                path_contains_n_step = False

            # if possible, fetch n_step if it wasn't already loaded
            if n_step is None and path_contains_n_step:
                with h5py.File(path, "r") as f:
                    n_step = int(f.attrs["n_step"][0])
        except FileNotFoundError:
            if kind is file_kind:
                path_descr = "path from argument"
            elif is_explicitly_mandated:
                path_descr = "inferred path"
            else:
                continue  # <- in this case, it's ok that we didn't read the data
            raise FileNotFoundError(
                f"unable to open {path_descr} (that contains {kind!s} data): {path!s}"
            ) from None

    return TestingDset(
        path=snap, n_step=n_step, field_data=field_data, particle_data=particle_data
    )


# the old testing framework had a somewhat custom file format called a "fiducial file"


@dataclasses.dataclass
class FiducialData:
    n_step: int
    particle_data: dict[tuple[str, str], np.ndarray]
    field_data: dict[str, np.ndarray]


def load_fiducial_file(path: os.PathLike) -> FiducialData:
    particle_data = {}
    field_data = {}
    with h5py.File(path, "r") as f:
        n_step = int(f.attrs["n_step"][0])
        for name in f:
            arr = f[name][...]
            if name == "particle_density":
                continue
            elif name == "potential":
                field_data["grav", name] = arr
            elif arr.ndim == 3:
                field_data["fluid", name] = arr
            else:
                particle_data["io", name] = arr
    _reorder_particle_data(particle_data)
    return FiducialData(
        n_step=n_step, particle_data=particle_data, field_data=field_data
    )
