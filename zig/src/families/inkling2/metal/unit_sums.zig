//! The opt-in for Inkling 2 Mini's tensor-unit sums (TF_INKLING2_UNIT_SUMS); unset keeps main's reduction kernels.

/// Whether a load builds the tensor-unit kernels: an M5-class GPU and the switch set to 1, never by default.
pub fn load(tensor_units: bool, opted: bool) bool {
    return tensor_units and opted;
}
