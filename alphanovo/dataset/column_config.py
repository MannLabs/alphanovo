from collections.abc import Sequence


class ColumnConfig:
    """Centralised definition of precursor/fragment column handling.

    This class provides class methods for building column lists. All column
    definitions are class variables, so no instance is needed. Helper methods
    return **copies** of the column lists so that callers can mutate them
    without affecting the class defaults.
    """

    default_precursor: Sequence[str] = (
        "charge",
        "precursor_mz",
        "rt",
        "rt_norm",
        "mods",
        "mod_sites",
        "sequence",
        "nAA",
        "spec_idx",
    )
    default_fragment: Sequence[str] = (
        "mz",
        "intensity",
    )

    mandatory_precursor: Sequence[str] = (
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
    )

    ms1_index_columns: Sequence[str] = (
        "flat_ms1_start_idx",
        "flat_ms1_stop_idx",
    )

    trace_index_columns: Sequence[str] = (
        "flat_trace_start_idx",
        "flat_trace_stop_idx",
    )

    sequence_coverage_col: str = "sequence_coverage"

    context_metadata_columns: Sequence[str] = (
        "metadata_project_name",
        "metadata_partition_name",
        "metadata_raw_name",
    )

    pif_column: str = "pif"

    @classmethod
    def build_precursor_columns(  # noqa: PLR0913, C901, PLR0912
        cls,
        custom: list[str] | None = None,
        *,
        include_sequence_coverage: bool = False,
        include_context_metadata: bool = False,
        include_fragment_indices: bool = True,
        include_ms1_indices: bool = False,
        include_trace_indices: bool = False,
        include_pif: bool = False,
    ) -> list[str]:
        """Return a new list of precursor columns.

        Parameters
        ----------
        custom
            Custom column list supplied by the user. If *None*, the
            ``default_precursor`` list is used.
        include_sequence_coverage
            Whether to ensure the *sequence_coverage* column is present. This
            is handy when ``min_sequence_coverage`` filtering is applied.
        include_fragment_indices
            Whether to append ``flat_frag_start_idx`` / ``flat_frag_stop_idx``.
            Materialized datasets with embedded spectra don't need them.
        include_ms1_indices
            Whether to append ``flat_ms1_start_idx`` / ``flat_ms1_stop_idx``
            for loading parent MS1 peaks.
        include_trace_indices
            Whether to append ``flat_trace_start_idx`` / ``flat_trace_stop_idx``
            for loading precursor XIC traces.
        include_pif
            Whether to append the ``pif`` (Precursor Intensity Fraction) column.
        """
        cols: list[str] = list(custom) if custom is not None else list(cls.default_precursor)

        if include_fragment_indices:
            for mandatory in cls.mandatory_precursor:
                if mandatory not in cols:
                    cols.append(mandatory)

        if include_ms1_indices:
            for col in cls.ms1_index_columns:
                if col not in cols:
                    cols.append(col)

        if include_trace_indices:
            for col in cls.trace_index_columns:
                if col not in cols:
                    cols.append(col)

        if include_sequence_coverage and cls.sequence_coverage_col not in cols:
            cols.append(cls.sequence_coverage_col)

        if include_context_metadata:
            for col in cls.context_metadata_columns:
                if col not in cols:
                    cols.append(col)

        if include_pif and cls.pif_column not in cols:
            cols.append(cls.pif_column)

        return cols

    @classmethod
    def build_fragment_columns(cls, custom: list[str] | None = None) -> list[str]:
        """Return fragment column list, defaulting to *mz,intensity*."""
        return list(custom) if custom is not None else list(cls.default_fragment)
