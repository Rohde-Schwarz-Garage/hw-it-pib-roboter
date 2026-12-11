"""Robot operations, movement limits, and software-stop coordination.

TODO: Check motor authorization and the SSR state before each pose. If
authorization is lost or the SSR turns off (including on timeout), abort the
gesture and discard its remaining poses. Do not restore power or resume
automatically; require fresh authorization and a new motion command.

The SSR reports its commanded output, not measured motor supply voltage.
An ON state does not confirm that a servo reached its target angle.
"""
