import h5py
import xarray as xr
import tomllib

from dataclasses import dataclass
from pathlib import Path, PosixPath
from numpy.typing import NDArray
from krisp.data.classes import Attributes, Configuration, GroupNotFoundError
from krisp.physics.atmosphere import altitude_from_pressure
from typing import Tuple, Any, Dict
from datetime import datetime, timedelta
from h5py import Dataset


@dataclass
class WaspamData:
    f3: NDArray
    f7: NDArray
    f: NDArray
    y3: NDArray
    y7: NDArray
    y: NDArray
    apriori: NDArray
    sx_diag: NDArray
    h2o: NDArray
    o3: NDArray
    temperature: NDArray
    p: NDArray
    z: NDArray
    start: int
    mid: int
    end: int
    iterations: int


class ConfigReader:
    """
    Configuration reader class
    """

    @classmethod
    def load(cls, path: PosixPath | Path) -> Configuration:
        """
        Loader method for ConfigReader. Loads a config from a path


        Parameters
        ----------
        path
            Path to the configuration file

        Returns
        -------
        Configuration
            The configuration as a Configuration class

        Raises
        ------
        FileNotFoundError:
            Raises if the configuration file cannot be found
        """

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")

        with path.open("rb") as f:
            config: Dict[str, Any] = tomllib.load(f)
            return Configuration(data=config)


class DataReader:
    """
    Data reader class for reading .h5 files into xarray Datasets.
    Cannot be instantiated — use DataReader.load(path) instead.
    """

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "DataReader cannot be instantiated. Use DataReader.load(path) instead.")

    @classmethod
    def load(
        cls,
        file: str | Path,
        group: str = "measurement",
        lims: None | Tuple = None,
    ) -> Tuple[xr.Dataset, xr.Dataset]:
        """
        Load data and provenance groups from an .h5 file.

        Parameters
        ----------
        file_path : str | Path
            Path to the .h5 file.
        group : str
            Measurement group name. Defaults to "measurement".

        Returns
        -------
        Tuple[xr.Dataset, xr.Dataset]
            Measurement data as the first element, provenance data as the second.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        GroupNotFoundError
            If either group is not found in the file.
        """
        path = Path(file)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")

        with h5py.File(path, "r") as fh:
            for grp_name in (group, "provenance"):
                if grp_name not in fh:
                    raise GroupNotFoundError(
                        f"Group '{grp_name}' not found in {path}.")

            data = cls._group_to_dataset(fh[group], read_dims=True)
            provenance = cls._group_to_dataset(
                fh["provenance"], read_dims=False)
            print(lims)
            if lims is not None:
                s = lims[0]
                e = lims[-1]
                data = data.isel(fb=slice(s, e))

        return data, provenance

    @classmethod
    def _group_to_dataset(cls, grp: h5py.Group, read_dims) -> xr.Dataset:
        data_vars = {}
        for name, obj in grp.items():
            if not isinstance(obj, h5py.Dataset):
                continue
            data = obj[()]
            if isinstance(data, bytes):
                data = data.decode()

            dims = cls._read_dims(obj, data.ndim) if read_dims else ()
            data_vars[name] = xr.DataArray(
                data, dims=dims, attrs=dict(obj.attrs))
        return xr.Dataset(data_vars, attrs=dict(grp.attrs))

    @staticmethod
    def _read_dims(ds: h5py.Dataset, ndim: int) -> Tuple[str, ...]:
        if "dims" not in ds.attrs:
            return tuple(f"dim_{i}" for i in range(ndim))
        raw = ds.attrs["dims"]
        if isinstance(raw, (bytes, str)):
            return (raw.decode() if isinstance(raw, bytes) else raw,)
        return tuple(d.decode() if isinstance(d, bytes) else str(d) for d in raw)


def read_apriori_file(path: Path) -> Dict:
    with h5py.File(path, "r") as fh:
        dct = {}
        for k, v in fh.items():
            dct[k] = {n: d[()] for n, d in v.items()}
    return dct


class WaspamReader:
    def __init__(self, fp):
        self.fp = fp

    def load_data(self):
        with h5py.File(self.fp, "r") as h5:
            # comb = h5["combined_spec"]
            tot = h5["tot"]
            met = h5["met"]
            aux = h5["aux"]
            w3 = h5["waspam3"]
            w7 = h5["waspam7"]
            # z = altitude_from_pressure(
            #    met["p"][()],
            #    met["temperature_profile"][()],
            # )
            self.data = WaspamData(
                f3=w3["f"][()],
                f7=w7["f"][()],
                f=tot["f"][()],
                y3=w3["ycorr"][()],
                y7=w7["ycorr"][()],
                y=tot["ycorr"][()],
                h2o=met["h2o_profile"][()],
                o3=met["o3_profile"][()],
                apriori=met["apriori"][()],
                sx_diag=met["sx_diag"][()],
                temperature=met["temperature_profile"][()],
                p=met["pret"][()],
                z=None,
                start=aux["start"][()],
                end=aux["end"][()],
                mid=aux["mid"][()],
                iterations=aux["iterations"][()]
            )
        return self.data


def get_waspam_from_h5(fp: Path | str):
    fp = Path(fp)
    out = {}
    with h5py.File(fp, "r") as h5:
        for timestamp, data in h5.items():
            ds = xr.Dataset(
                data_vars={
                    "avk": (["p", "pk"], data["avk"][()]),
                    "jacobian": (["f", "p"], data["jacobian"][()]),
                    "covmat_ss": (["p", "pk"], data["covmat_ss"][()]),
                    "covmat_so": (["p", "pk"], data["covmat_so"][()]),
                    "covmat_se": (["f", "fk"], data["covmat_se"][()]),
                    "q": (["p"], data["q"][()]),
                    "qa": (["p"], data["qa"][()]),
                    "dxdy": (["x", "f"], data["dxdy"][()]),
                    "z": (["p"], data["z"][()]),
                    "y": (["f"], data["y"][()]),
                    "yb": (["f"], data["yb"][()]),
                    "yf": (["f"], data["yf"][()]),
                    "residual": (["f"], data["residual"][()]),
                },
                coords={"f": data["f"][()], "p": data["p"]
                        [()], "x": data["x"][()]},
            )
            ds.attrs = {
                "src": data["src"][()],
                "convergence": data["convergence"][()],
                "start_cost": data["start_cost"][()],
                "end_cost": data["end_cost"][()],
                "end_ycost": data["end_ycost"][()],
                "iterations": data["iterations"][()],
            }
            out[int(timestamp)] = ds

    return out
