from importlib.resources import files

import yaml


def test_data_files_are_installed():
    """The YAML metadata is read with importlib.resources, so it must ship with the package."""
    for package, name in [("synthwave.data.understanding_society", "meta_metadata.yaml"),
                          ("synthwave.data.understanding_society", "opcodes.yaml"),
                          ("synthwave.data.alignment.uk", "ethnic_map.yaml"),
                          ("synthwave.data.eusilc", "maps.yaml")]:
        assert yaml.safe_load(files(package).joinpath(name).read_text()), (package, name)


def test_package_modules_import():
    """Modules that read package data at import time."""
    import synthwave.synthesizer.utils  # noqa: F401
    import synthwave.utils.uk.alignment_census  # noqa: F401
    import synthwave.utils.uk.preprocessing  # noqa: F401
