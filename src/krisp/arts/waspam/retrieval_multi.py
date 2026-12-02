from krisp.data.readers import WaspamReader, ConfigReader
from krisp.arts.tools import set_griddedfield3, make_se_diag
from krisp.arts.logger import get_logger
import pyarts
import numpy as np
from datetime import datetime
import xarray as xr
from pathlib import Path


class WaspamRetrieveMulti:
    def __init__(self, mfile, cfile):
        self.mfile = mfile
        self.cfile = cfile
        self.logger = get_logger()
        self.ws = pyarts.Workspace()
        self.blocks = 2

    def _load_measurement_and_config(self):
        # self.meas = WaspamReader(fp=self.mfile).load_data()
        self.meas = xr.load_dataset(self.mfile)
        self.attrs = self.meas.attrs
        self.f_common, self.y3_common, self.y7_common = interp_spec(self.meas)
        self.config = ConfigReader.load(self.cfile)

    def _set_defaults(self):
        # initialise workspace variables for retrieval
        self.ws.x = np.array([])
        self.ws.yf = np.array([])
        self.ws.jacobian = np.array([[]])

        # initialise retrieval framework
        self.ws.jacobianInit()
        self.ws.retrievalDefInit()

        # %% agendas
        self.ws.ppath_agendaSet(option="FollowSensorLosPath")
        self.ws.iy_main_agendaSet(option="Emission")
        self.ws.surface_rtprop_agendaSet(
            option="Specular_NoPol_ReflFix_SurfTFromt_surface")
        self.ws.ppath_step_agendaSet(option="GeometricPath")
        self.ws.iy_space_agendaSet(option="CosmicBackground")
        self.ws.iy_surface_agendaSet(option="UseSurfaceRtprop")
        self.ws.water_p_eq_agendaSet(option="MK05")

        # %% calculations
        self.ws.iy_unit = "PlanckBT"
        self.ws.ppath_lmax = self.config["defaults"]["ppath_lmax"]
        self.ws.ppath_lraytrace = self.config["defaults"]["ppath_lraytrace"]
        self.ws.rt_integration_option = "default"
        self.ws.nlteOff()
        self.ws.refellipsoidEarth(model="Sphere")

        # %% species and line absorption
        # water vapour common isotopologue
        self.ws.abs_speciesSet(species=["H2O-161"])
        self.ws.abs_lines_per_speciesReadSpeciesSplitCatalog(
            basename=self.lines)
        self.ws.abs_lines_per_speciesCutoff(option="ByLine", value=10e9)

        # %% sensor
        self.ws.stokes_dim = 1
        self.ws.atmosphere_dim = 1

        # %% grids and planet
        self.ws.AtmosphereSet1D()
        self.logger.info("Successfully set defaults in arts")

    def _set_atmosphere(self):

        self.ws.xa = self.meas.apriori.values
        self.ws.p_grid = self.meas.p.values
        self.ws.lat_grid = np.array([])
        self.ws.lon_grid = np.array([])
        self.ws.AtmRawRead(basename=self.atm)
        self.ws.z_surface = [[self.config["atmosphere"]["z_surface"]]]
        gf_t = set_griddedfield3(
            pressure=self.meas.p.values,
            latitude=0,
            longitude=0,
            data=self.meas.waccm_temperature_interp.values,
        )
        gf_h2o = set_griddedfield3(
            pressure=self.meas.p.values,
            latitude=0,
            longitude=0,
            data=self.meas.waccm_h2o_interp.values,
        )
        gf_z = set_griddedfield3(self.meas.p.values,
                                 latitude=0,
                                 longitude=0,
                                 data=self.meas.waccm_z_interp.values)
        self.ws.t_field_raw = gf_t
        self.ws.z_field_raw = gf_z
        self.ws.vmr_field_raw.value[0] = gf_h2o
        self.ws.AtmFieldsCalc(vmr_zeropadding=1)
        self.ws.t_surface = self.ws.t_field.value[0]
        self.ws.surface_scalar_reflectivity = [1]
        self.logger.info("Successfully set atmosphere in arts")

    def _set_measurement(self):
        timestamp = self.meas.attrs["mid"]
        dt = datetime.fromtimestamp(timestamp)
        time = pyarts.arts.Time(dt)
        arr_of_time = pyarts.arts.ArrayOfTime(self.blocks, time)
        self.ws.sensor_time = arr_of_time
        offset = self.config["measurement"]["y_offset"]

        y_concat = np.concatenate(
            [self.y3_common + offset, self.y7_common + offset])
        if not np.isfinite(y_concat).all():
            self.logger.error("Spectra is not finite")
            return

        self.ws.y = y_concat
        self.ws.yf = []
        self.ws.y_baseline = y_concat * 0
        self.ws.f_backend = self.f_common

        # fill = np.var(self.meas.y[0:100])
        fills = []
        quad3, gauss3, nu03 = make_se_diag(self.f_common, self.y3_common)
        quad7, gauss7, nu07 = make_se_diag(self.f_common, self.y7_common)
        fills = [gauss3, gauss7]
        se_diag = np.concatenate(fills)
        import scipy.sparse as sp

        self.ws.covmat_seSet(covmat=pyarts.arts.Sparse(
            sp.diags(se_diag, format="csr")))
        self.ws.covmat_seAddInverseBlock(
            block=pyarts.arts.Sparse(sp.diags(1.0 / se_diag, format="csr"))
        )
        self.logger.info("Successfully set measurements in arts")

    def _set_sensor(self):

        n = len(self.f_common)
        fe = self.f_common[-1]
        fs = self.f_common[0]
        res = (fe - fs) / n
        self.ws.backend_channel_responseFlat(resolution=res)
        self.ws.sensor_response_pol_grid = np.array(
            self.config["sensor"]["sensor_response_pol_grid"]
        )
        self.ws.sensor_response_dlos_grid = [
            self.config["sensor"]["sensor_response_dlos_grid"]]

        # -- CHECK THIS: Might be to simple
        # self.ws.f_grid = np.linspace(fs - res, fe + res, n)
        fs = self.f_common[0] - 2e6
        fe = self.f_common[-1] + 2e6
        res = (fe - fs) / (2 * n)
        fg = np.linspace(fs - res, fe + res, 2 * n)
        self.ws.f_grid = fg
        self.ws.sensor_pos = np.array(
            [[self.config["sensor"]["sensor_pos"]] * self.blocks]).T
        self.ws.sensor_los = np.array(
            [[self.config["sensor"]["sensor_los"]] * self.blocks]).T

        @pyarts.workspace.arts_agenda(ws=self.ws, set_agenda=True)
        def sensor_response_agenda(ws):
            ws.AntennaOff()
            ws.sensor_responseInit(sensor_norm=1)
            ws.sensor_responseBackend(sensor_norm=1)

        # Gaussian beam
        # self.ws.mblock_dlos = self.ws.sensor_los

        # self.ws.antenna_responseGaussianConstant(
        #    fwhm=3.5,
        #    grid_width=7.0,
        #    grid_npoints=41,
        #    do_2d=0
        # )
        self.ws.sensor_response_agenda.value.execute(self.ws)
        self.logger.info("Successfully set sensor variables in arts")

    def _set_retrieval_quantities(self):
        clip_lo = 1e-8
        clip_hi = 2e-3

        @pyarts.workspace.arts_agenda(ws=self.ws, set_agenda=True)
        def inversion_iterate_agenda(ws):
            ws.Ignore(ws.inversion_iteration_counter)
            ws.xClip(ijq=0, limit_low=clip_lo, limit_high=clip_hi)
            ws.x2artsAtmAndSurf()
            ws.x2artsSensor()
            ws.yCalc(y=ws.yf)
            ws.VectorAddElementwise(ws.yf, ws.yf, ws.y_baseline)
            ws.jacobianAdjustAndTransform()

        p = self.meas.p.values / 1e2
        sigma = self.meas.sx_diag.values - 0.5e-6
        # sigma = self.meas.sx_diag.values

        sigma = np.array(sigma)
        self.ws.retrievalAddAbsSpecies(
            species="H2O-161",
            covmat_block=pyarts.arts.Sparse(np.diag(sigma**2)),
            unit="vmr",
            g1=self.ws.p_grid,
            g2=self.ws.lat_grid.value,
            g3=self.ws.lon_grid.value,
        )

        self.ws.retrievalAddPolyfit(
            poly_order=self.config["retrieval"]["poly_order"],
            no_pol_variation=0,
            no_los_variation=0,
            sensor_response_pol_grid=self.ws.sensor_response_pol_grid.value,
            sensor_response_dlos_grid=self.ws.sensor_response_dlos_grid.value,
        )

        for v in self.config["retrieval"]["poly_var"]:
            self.ws.covmat_sxAddBlock(block=np.diag([v] * self.blocks).T)

        # -- Frequency shift
        fs_df = self.config["retrieval"]["fs_df"]
        fs_var = self.config["retrieval"]["fs_var"]
        fs_block = fs_var
        fs_inv_block = 1.0 / fs_var
        self.ws.retrievalAddFreqShift(
            covmat_block=[[fs_block]],
            covmat_inv_block=[[fs_inv_block]],
            df=fs_df,
        )
        if "period_lengths" in self.config["retrieval"].keys():
            period_lengths = self.config["retrieval"]["period_lengths"]
            period_var = self.config["retrieval"]["period_var"]
            elements = 2 * self.blocks
            covmat_sine = pyarts.arts.Sparse(
                np.diag([period_var] * elements),
            )

            self.ws.retrievalAddSinefit(
                period_lengths=[float(p) for p in period_lengths],
                covmat_block=covmat_sine,
                no_pol_variation=0,
                no_los_variation=0,
                no_mblock_variation=0,
                sensor_response_pol_grid=self.ws.sensor_response_pol_grid.value,
                sensor_response_dlos_grid=self.ws.sensor_response_dlos_grid.value,
            )
            for p in period_lengths:
                self.logger.warning(
                    f"Adding sine fit with period: {p / 1e6} MHz")
            n_sine = len(self.config["retrieval"]["period_lengths"]) * elements
        else:
            n_sine = 0

        n_poly = self.config["retrieval"]["poly_order"] + 1
        n_poly = self.blocks * n_poly
        n_extra = n_sine + n_poly + 1

        self.ws.xa.value = np.append(self.ws.xa.value, np.zeros(n_extra))
        self.logger.info("Successfully set retrieval quantities in arts")

    def _compute_checks(self):
        """touch unused fields, close the retrieval definition and run the checks."""

        self.ws.Touch(self.ws.rtp_mag)  # magnetic field
        self.ws.Touch(self.ws.rtp_los)  # line of sight
        self.ws.Touch(self.ws.rtp_pressure)  # pressure
        self.ws.Touch(self.ws.rtp_temperature)  # temperature
        self.ws.Touch(self.ws.rtp_nlte)  # NLTE temperature ratio
        self.ws.Touch(self.ws.rtp_vmr)  # volume mixing ratio

        self.ws.Touch(self.ws.wind_u_field)
        self.ws.Touch(self.ws.wind_v_field)
        self.ws.Touch(self.ws.wind_w_field)
        self.ws.Touch(self.ws.time)
        self.ws.cloudboxOff()

        # close the retrieval definition and prepare the related self.wsVs
        self.ws.retrievalDefClose()

        # compute checks
        self.ws.propmat_clearsky_agendaAuto()
        self.ws.atmgeom_checkedCalc()
        self.ws.lbl_checkedCalc()
        self.ws.atmfields_checkedCalc()
        self.ws.cloudbox_checkedCalc()
        self.ws.sensor_checkedCalc()
        self.ws.propmat_clearsky_agenda_checkedCalc()

    def _compute_post_oem(self):
        self.ws.avkCalc()
        self.ws.covmat_ssCalc()
        self.ws.covmat_soCalc()
        self.ws.retrievalErrorsExtract()
        self.ws.x2artsSensor()

    def _run_OEM(self):
        self.logger.info(f"Starting retrieval on {self.mfile}")
        self.ws.OEM(
            method="lm",
            lm_ga_settings=self.config["retrieval"]["lm_ga_settings"],
            display_progress=1,
            max_iter=self.config["retrieval"]["max_iter"],
            max_start_cost=500,
            verbosity=10,
        )

    def _get_catalogue_data(self):
        home = Path.home()
        arts_dir = home / ".cache/arts"
        month = datetime.fromtimestamp(self.meas.attrs["mid"]).month
        match month:
            case 1:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 2:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 3:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 4:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 5:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 6:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-summer/subarctic-summer"
            case 7:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-summer/subarctic-summer"
            case 8:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-summer/subarctic-summer"
            case 9:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-summer/subarctic-summer"
            case 10:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 11:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"
            case 12:
                atm = "arts-xml-data-2.6.18/planets/Earth/Fascod/subarctic-winter/subarctic-winter"

        self.lines = str(arts_dir / self.config["paths"]["lines"]) + "/"
        self.atm = str(arts_dir / atm)

    def run(self):
        self._get_catalogue_data()
        self._set_defaults()
        self._set_atmosphere()
        self._set_measurement()
        self._set_sensor()
        self._set_retrieval_quantities()
        self._compute_checks()
        self._run_OEM()
        self._compute_post_oem()
        self._save_retrieval()

    def _save_retrieval(self):

        # set path
        dt = datetime.fromtimestamp(self.meas.attrs["mid"])
        dt = dt.isoformat()
        outdir = get_outdir()

        # CHANGE BACK TO nc
        outpath = f"{outdir}/{dt}.nc"

        # get data from WSV
        n = len(self.ws.p_grid.value)

        f = self.ws.f_backend.value.value
        p = self.ws.p_grid.value.value
        y = self.ws.y.value.value.reshape(2, len(f))
        yf = self.ws.yf.value.value.reshape(2, len(f))
        yb = self.ws.y_baseline.value.value.reshape(2, len(f))
        x = self.ws.x.value.value
        avk = self.ws.avk.value.value
        xa = self.ws.xa.value.value
        covmat_ss = self.ws.covmat_ss.value.value[0:len(p), 0:len(p)]
        covmat_so = self.ws.covmat_ss.value.value[0:len(p), 0:len(p)]
        zgrid = self.ws.z_field.value.flatten()
        diagnostics = self.ws.oem_diagnostics.value

        # get for each block

        ds = xr.Dataset(
            coords={
                "f": f,
                "p": p,
            },
            data_vars={
                "y3": (["f"], y[0]),
                "y7": (["f"], y[1]),
                "yf3": (["f"], yf[0]),
                "yf7": (["f"], yf[1]),
                "yb3": (["f"], yb[0]),
                "yb7": (["f"], yb[1]),
                "q": (["p"], x[0:len(p)]),
                "qa": (["p"], xa[0:len(p)]),
                "avk": (["p", "pk"], avk[0:len(p), 0:len(p)]),
                "covmat_ss": (["p", "pk"], covmat_ss),
                "covmat_so": (["p", "pk"], covmat_so),
                "z": (["p"], zgrid),
                "waccm_h2o": (["p"], self.meas.waccm_h2o_interp.values)
            }
        )

        ds.attrs = {
            "convergence": diagnostics[0],
            "start_cost": diagnostics[1],
            "end_cost": diagnostics[2],
            "end_ycost": diagnostics[3],
            "oem_iterations": diagnostics[4],
            "timestamp": self.meas.attrs["mid"],
            "iterations": self.meas.attrs["iterations"]
        }
        for values in self.config.values():
            for k, v in values.items():
                ds.attrs[k] = v
        ds.to_netcdf(outpath)
        outpath = Path(outpath)
        self.logger.info(f"Saved retrieval in {outpath}")


def get_outdir():
    home = Path.home()
    wp = home / "databear" / "cWASPAM"
    l2 = wp / "L2" / "multipol"
    if not l2.exists():
        l2.mkdir(parents=True)
    return l2


def interp_spec(data):
    scale = 20.885e9
    f0 = 22.23508e9

    fmin = 22.2420e9
    fmax = 22.2428e9

    # y3
    f = data.f3.values + scale
    mask = (f >= fmin) & (f <= fmax)
    spectra3 = data.y3.values
    freq = f.copy()
    corrected3 = spectra3.copy()
    good = ~mask & np.isfinite(spectra3) & np.isfinite(freq)
    corrected3[mask] = np.interp(freq[mask], freq[good], spectra3[good])
    corrected3 = corrected3[::-1]

    idx = np.argmax(corrected3)
    df = (data.f3.values[idx] + scale) - f0
    f3 = data.f3.values + scale - df

    # y7
    f = data.f7.values + scale
    mask = (f >= fmin) & (f <= fmax)
    spectra7 = data.y7.values
    freq = f.copy()
    corrected7 = spectra7.copy()
    good = ~mask & np.isfinite(spectra7) & np.isfinite(freq)
    corrected7[mask] = np.interp(freq[mask], freq[good], spectra7[good])

    idx = np.argmax(corrected7)
    df = (data.f7.values[idx] + scale) - f0
    f7 = data.f7.values + scale - df

    freq_common = f3
    spec_h_common = corrected3
    freq_v = f7
    spec_v = corrected7

    spec_v_common = np.interp(
        freq_common,
        freq_v,
        spec_v,
    )

    return freq_common, spec_h_common, spec_v_common
