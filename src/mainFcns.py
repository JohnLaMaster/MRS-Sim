import copy
import json
import math
import os
from collections import OrderedDict

import numpy as np
from scipy.io import savemat as io_savemat
from .aux import sample_baselines, sample_resWater, sort_parameters, concat_dict
from .NIfTIMRS import Mat2NIfTI_MRS
from .physics_model import PhysicsModel
from types import SimpleNamespace

__all__ = ['prepare', '_save', 'simulate']


def prepare(config_file):
    # Load the config file (a path to a JSON file, or an already loaded dict)
    if isinstance(config_file, dict):
        config = copy.deepcopy(config_file)
    else:
        with open(config_file) as file:
            config = json.load(file)

    confg_kys = config.keys()
    parameters = config["parameters"] if "parameters" in confg_kys else None
    resWater_cfg = config["resWater_cfg"] if "resWater_cfg" in confg_kys else None
    baseline_cfg = config["baseline_cfg"] if "baseline_cfg" in confg_kys else None

    config = SimpleNamespace(**config)
    p = 1 - config.drop_prob # probability of including a variable for a given data sample
    totalEntries = config.totalEntries

    # Define and initialize the physics model
    pm = PhysicsModel(PM_basis_set=config.PM_basis_set,
                      TE=config.TE)
    pm.initialize(metab=config.metabolites, 
                  basisFcn_len=config.basis_fcn_length,
                  b0=config.b0,
                  coil_fshift=config.coil_fshift,
                  coil_phi0=config.coil_phi0,
                  coil_phi1=getattr(config, 'coil_phi1', False),
                  coil_sens=config.coil_sens,
                  cropRange=config.cropRange,
                  difference_editing=False,
                  eddycurrents=config.eddy,
                  fshift_i=config.fshift_i,
                  image_resolution=config.image_resolution,
                  length=config.spectrum_length,
                  lineshape=config.lineshape,
                  num_coils=config.num_coils,
                  ppm_ref=config.ppm_ref,
                  spectral_resolution=config.spectral_resolution,
                  spectralwidth=config.spectralwidth,
                #   snr_metab=config.snr_metab,
                  wrt_metab=config.wrt_metab,
                  snr_metab=config.snr_metab,
                  snr_part=getattr(config, 'snr_part', 'real'),)
    config.header = pm.header

    # print(pm.index)
    if parameters: 
        pm.set_parameter_constraints(parameters)
        # TODO: I want to be able to add parameters using this function even if they don't appear in the metabolite database
    ind = pm.index
    # print("ind: ",ind)
    # print("ind['metabolites']: ",ind['metabolites'])
    l = len(ind['metabolites'])

    
    print('>>> Metabolite Quantities')
    for k, v in ind.items():
        if isinstance(v, tuple):
            ind[k] = list(ind[k])
            for i, val in enumerate(v): ind[k][i] = int(val)
            ind[k] = tuple(ind[k])
        else:
            ind[k] = int(v)

    ind['mac'] = tuple([v for k, v in ind.items() if 'mm' in k]) 
    ind['lip'] = tuple([v for k, v in ind.items() if 'lip' in k]) 

    return config, resWater_cfg, baseline_cfg, pm, l, ind, p, totalEntries  


def _save(path: str, 
          spectra: np.ndarray, 
          fits: np.ndarray, 
          baselines: np.ndarray, 
          reswater: np.ndarray, 
          parameters: np.ndarray, 
          quantities: dict, 
          snr: dict,
          cropRange: list, 
          ppm: np.ndarray,
          header: dict,
          crlb: dict=None,
          crlb_info: dict=None):
    print('>>> Saving Spectra')
    base, _ = os.path.split(path)
    os.makedirs(base, exist_ok=True)

    mdict = {'spectra': spectra,
             'spectral_fit': fits,
             'baselines': baselines if not isinstance(baselines, type(None)) else [],
             'residual_water': reswater if not isinstance(reswater, type(None)) else [],
             'params': parameters,
             'quantities': quantities,
             'cropRange': cropRange,
             'ppm': ppm,
             'header': header
            }
    if snr:   # metabolite-level SNRs (optional, config "metab_snr")
        mdict['SNR'] = snr
        _save_snr_table(path, snr, parameters)
    if crlb is not None:
        mdict['CRLB'] = crlb
        mdict['CRLB_info'] = crlb_info
    io_savemat(path + '.mat', do_compression=True, mdict=mdict)
    print(path + '.mat')
    return path + '.mat'



def _save_snr_table(path: str, snr: dict, parameters):
    """<path>_SNR.csv: one row per spectrum, the sampled target SNR and every metabolite's spectral and
    power SNR (both linear: signal / one standard deviation of the noise in the same domain; spectral: peak of
    |real spectrum|, power: RMS of the FID, as in MRSValidate)."""
    import pandas as pd
    try:
        spectral = np.asarray(snr['spectral'], dtype=float)
        power = np.asarray(snr.get('power'), dtype=float)
        names = list(parameters.keys())[:spectral.shape[1]] if isinstance(parameters, dict) \
            else [f'metab{i}' for i in range(spectral.shape[1])]   # metabolite columns come first
        cols = {}
        if isinstance(parameters, dict) and 'snr' in parameters:
            cols['target_SNR'] = np.asarray(parameters['snr'], dtype=float).ravel()
        df = pd.concat([pd.DataFrame(cols),
                        pd.DataFrame(spectral, columns=[f'{n}_spectralSNR' for n in names]),
                        pd.DataFrame(power, columns=[f'{n}_powerSNR' for n in names])], axis=1)
        df.to_csv(path + '_SNR.csv', index_label='spectrum', float_format='%.6g')
    except Exception as e:  # noqa: BLE001  (the .mat keeps the values either way)
        print(f'metabolite-level SNR table not written: {e}')


def simulate(inputs, args=None, progress=None):
    """progress: optional callable(done, total, outputs) called after each step."""
    config, resWater_cfg, baseline_cfg, pm, l, ind, p, totalEntries, params, presim_baseline, presim_reswater = inputs
    '''
    Begin simulating and saving the spectra
    '''
    first = True
    step = args.stepSize
    threshold = args.batchSize
    path = args.savedir + '/dataset_spectra'
    if getattr(config, 'NIfTIMRS', False):
        # JTL 30.12.26: the export also gets the model's components (metabolites, then MMs, then lipids,
        # spelled as in the basis set), because config.metabolites is reordered by the model
        # save2nifti = Mat2NIfTI_MRS(combine_complex=True, test_output=True, cfg=vars(config))
        save2nifti = Mat2NIfTI_MRS(combine_complex=True, test_output=True,
                                   cfg={**vars(config), '_components': list(pm._metab)})
    counter = 0
    for i in range(0,config.totalEntries,step):
        n = min(i+step, params.shape[0])
        # b = sample_baselines(n-i, **baseline_cfg)
        # print(f'type(b): {type(b)}')
        outputs = pm.forward(params=params[i:n,:], 
                             diff_edit=None,
                             b0=config.b0,
                             gen=True, 
                             eddy=config.eddy,
                             fids=config.fids,
                             phi0=config.phi0,
                             phi1=config.phi1,
                             noise=config.noise, 
                             apodize=config.apodize,
                             offsets=True if baseline_cfg or resWater_cfg else False,
                             fshift_g=config.fshift_g,
                             fshift_i=config.fshift_i,
                             resample=config.resample,
                             baselines=sample_baselines(n-i, **baseline_cfg) if baseline_cfg else False,
                             coil_phi0=config.coil_phi0,
                             coil_phi1=getattr(config, 'coil_phi1', False),
                             coil_sens=config.coil_sens,
                             snr_combo='transient' if getattr(config, 'snr_combo', None)=='transient' else 'combined',
                             magnitude=config.magnitude,
                             multicoil=config.num_coils,
                             zero_fill=config.zero_fill,
                             broadening=config.broadening,
                             coil_fshift=config.coil_fshift,
                             residual_water=sample_resWater(n-i, **resWater_cfg) if resWater_cfg else False,
                             drop_prob=config.drop_prob,
                             presim={'baseline':presim_baseline,'reswater':presim_reswater},
                             compute_crlb=getattr(config, 'crlb', False),
                             crlb_cfg=getattr(config, 'crlb_cfg', None),
                             metab_snr=getattr(config, 'metab_snr', True))
        crlb_step, crlb_info = outputs[7] if len(outputs) > 7 else (None, None)
        ppm = pm.ppm.numpy()
        if progress is not None:
            progress(n, params.shape[0], outputs)

        if first:
            spectra, fit, baseline, reswater, parameters, quantities, snr = outputs[:7]
            crlb = crlb_step
            first = False
        else:
            spectra = np.concatenate([spectra, outputs[0]], axis=0)
            fit = np.concatenate([fit, outputs[1]], axis=0)
            baseline = np.concatenate([baseline, outputs[2]], axis=0) if baseline is not None else None
            reswater = np.concatenate([reswater, outputs[3]], axis=0) if reswater is not None else None
            parameters = np.concatenate([parameters, outputs[4]], axis=0)
            quantities = concat_dict(quantities, outputs[5])
            snr = concat_dict(snr, outputs[6])
            crlb = concat_dict(crlb, crlb_step) if crlb is not None else None
        if config.totalEntries>threshold and (i+step) % threshold==0:
            new_path = _save(path=path + '_{}'.format(counter), 
                             spectra=spectra, 
                             fits=fit,
                             baselines=baseline, 
                             reswater=reswater, 
                             parameters=sort_parameters(parameters, ind), 
                             quantities=quantities, 
                             snr=snr, 
                             cropRange=pm.cropRange, 
                             ppm=ppm,
                             header=config.header,
                             crlb=crlb, crlb_info=crlb_info)
            print('new_path: ',new_path)
            if getattr(config, 'NIfTIMRS', False):
                save2nifti.forward(datapath=new_path)
                # JTL 29.12.26: NIfTI-MRS only (config save_mat: false): the .mat was the converter's input
                if not getattr(config, 'save_mat', True): os.remove(new_path)
            first = True
            counter += 1
            print('>>> ** {} ** <<<'.format(counter))
        elif ((i+step) >= params.shape[0]):
            new_path = _save(path=path + '_{}'.format(counter), 
                             spectra=spectra, 
                             fits=fit,
                             baselines=baseline, 
                             reswater=reswater, 
                             parameters=sort_parameters(parameters, ind), 
                             quantities=quantities, 
                             snr=snr, 
                             cropRange=pm.cropRange, 
                             ppm=ppm,
                             header=config.header,
                             crlb=crlb, crlb_info=crlb_info)
            print('new_path: ',new_path)
            if getattr(config, 'NIfTIMRS', False):
                save2nifti.forward(datapath=new_path)
                # JTL 29.12.26: NIfTI-MRS only (config save_mat: false): the .mat was the converter's input
                if not getattr(config, 'save_mat', True): os.remove(new_path)
    return path
