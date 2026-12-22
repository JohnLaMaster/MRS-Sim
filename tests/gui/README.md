GUI tests use NiceGUI's simulated user (no browser):

    .venv/bin/pip install pytest pytest-asyncio
    cd tests/gui && ../../.venv/bin/python -m pytest -q

`test_fit.py` needs Osprey `fitting_parameters.mat` folders (`OCC-processed`, `PAR-processed`);
point `MRSSIM_OSPREY_DIR` at their parent folder, otherwise that test is skipped.
