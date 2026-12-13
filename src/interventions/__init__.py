"""Data-level interventions, one file per method.

Each method is a standalone script with the same command line interface, so the
grid runner can call any of them without knowing which it is, and so two people
working on two methods never edit the same file.

    contract.py    shared helpers and the output contract
    _template.py   copy this to start a new method

Add your method as ``src/interventions/<your_method>.py``. See CONTRIBUTING.md.
"""
