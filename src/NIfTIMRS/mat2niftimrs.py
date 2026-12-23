import datetime
import json
import os
import pickle

import h5py
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import scipy.io as io
from pathlib import Path

from src.aux import loadmat_as_dict
from .convention_testing import test_nifti_mrs_conventions

# from torch.nn import Module

__all__ = ['Mat2NIfTI_MRS']


class Mat2NIfTI_MRS():
    '''
    This class is used to convert the simulated data in .mat files from MRS-Sim to
    NIfTI-MRS format. 
    '''
    def __init__(self,
                 combine_complex: bool=True,
                 test_output: bool=True,
                 cfg: dict=None,
                 ):
        self.combine_complex = combine_complex
        self.test = test_output
        self.cfg = dict(cfg or {})


    def forward(self,
                datapath: str,
                reshape: list=None,
                label: str=None
               ):
        """Write <datapath stem>.nii.gz (noisy) and <stem>_noise_free.nii.gz next to the .mat file.

        Uses src/NIfTIMRS/export.py, which follows the NIfTI-MRS standard and validates every file with
        the reference nifti_mrs package. `reshape` and `label` are kept for compatibility and ignored.
        """
        from .export import export
        return export(datapath, cfg=self.cfg, validate=self.test)


    # ---- previous implementation, kept for reference (wrote spectra, not FIDs) ----
    def write_NIfTIMRS(self, 
                       specDataCmplx, 
                       currNiftiOrientation, 
                       header, 
                       json_full,
                       save_path,
                       save_name,
                       meta_dict
                       ):
        # Write the NIfTI-MRS file
        newobj = nib.nifti2.Nifti2Image(specDataCmplx, currNiftiOrientation.Q44)

        # Write new header
        pixDim = newobj.header['pixdim']
        pixDim[4] = header['dwelltime']
        newobj.header['pixdim'] = pixDim

        # Set q_form >0
        newobj.header.set_qform(currNiftiOrientation.Q44)

        # Set version information 
        newobj.header['intent_name'] = b'MRS-Sim_v0_0'

        # Write extension with encode 44
        extension = nib.nifti1.Nifti1Extension(44, json_full.encode('UTF-8'))
        newobj.header.extensions.append(extension)

        # # From nii obj and write    
        nib.save(newobj, os.path.join(save_path, save_name + '.nii.gz'))

        if self.test:
            # Check the integrity of the stored data and header information
            self.test_output(save_path, save_name, specDataCmplx, json_full, meta_dict)


    def set_metadata(self, path: str, header):
        spectrometer_frequency_hz = header['carrier_frequency']
        nucleus_str = '1H'

        echo_time_s = header['TE'] / 1000
        repetition_time_s = 'NA'

        DeviceSerialNumber = 'NA'
        Manufacturer = 'MRS-Sim'
        ManufacturersModelName = 'NA'
        SoftwareVersions = 'NA'

        PatientDoB = 'NA'
        PatientName = 'NA'
        PatientPosition = 'HFS'
        PatientSex = 'NA'
        PatientWeight = 0

        conversion_method = 'Manual'
        conversion_time = datetime.datetime.now().isoformat(sep='T',timespec='milliseconds')
        original_file = [path]

        dim_dict = {}

        meta_dict = {**dim_dict,
                    'SpectrometerFrequency':[spectrometer_frequency_hz,],
                    'ResonantNucleus':[nucleus_str,],
                    'EchoTime':echo_time_s,
                    'RepetitionTime':repetition_time_s,             
                    'DeviceSerialNumber':DeviceSerialNumber,
                    'Manufacturer':Manufacturer,
                    'ManufacturersModelName':ManufacturersModelName,
                    'SoftwareVersions':SoftwareVersions,
                    'PatientDoB':PatientDoB,
                    'PatientName':PatientName,
                    'PatientPosition':PatientPosition,
                    'PatientSex':PatientSex,
                    'PatientWeight':PatientWeight,
                    'ConversionMethod':conversion_method,
                    'ConversionTime':conversion_time,
                    'OriginalFile':original_file}

        return json.dumps(meta_dict), meta_dict


    def test_output(self, save_path, save_name, specDataCmplx, json_full, meta_dict):
        # Write hdf5 to check against using original information
        base_name = os.path.join(save_path, save_name)
        with h5py.File(base_name +'.h5', 'w') as h5f:
            h5f.create_dataset(save_name+'_data', data=specDataCmplx)
            h5f.create_dataset(save_name+'_header_ext', data=json_full)

        # Load NIfTI file
        check_nifti = nib.load(base_name + '.nii.gz')

        # Load h5py file
        with h5py.File(base_name + '.h5','r') as h5f:
            check_hdf5 = h5f[save_name+'_data'][:]
            
        # Compare header and data from NIfTI and h5py
        assert np.allclose(check_nifti.get_fdata(dtype=np.complex64),specDataCmplx)
        assert np.allclose(check_nifti.get_fdata(dtype=np.complex64),check_hdf5)

        loaded_he_content = json.loads(check_nifti.header.extensions[0].get_content())

        assert loaded_he_content == meta_dict
        
        # ---- NIfTI-MRS format convention tests ----
        test_nifti_mrs_conventions(
            save_path,
            save_name,
            expected_peak_ppm=4.65,   # set to your dominant simulated peak
            ppm_reference=4.65,
            allow_unlocalised=True,   # True for simulations
        )

        # Delete testing data
        os.remove(base_name +'.h5')
        del loaded_he_content
