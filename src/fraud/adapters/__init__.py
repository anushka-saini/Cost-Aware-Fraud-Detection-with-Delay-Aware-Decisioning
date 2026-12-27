"""Dataset adapters (raw file -> standard schema). See ``fraud.adapters.base``."""

from fraud.adapters.base import STANDARD, Adapter, DataMissing


def adapter_for(config) -> Adapter:
    name = config["data"]["adapter"]
    if name == "paysim":
        from fraud.adapters.paysim import PaySimAdapter
        return PaySimAdapter(config)
    if name == "ieee_cis":
        from fraud.adapters.ieee_cis import IEEECISAdapter
        return IEEECISAdapter(config)
    if name == "sparkov":
        from fraud.adapters.sparkov import SparkovAdapter
        return SparkovAdapter(config)
    if name == "csv":
        from fraud.adapters.csv_mapping import CSVMappingAdapter
        return CSVMappingAdapter(config)
    raise ValueError(f"Unknown adapter {name!r}")


__all__ = ["STANDARD", "Adapter", "DataMissing", "adapter_for"]
