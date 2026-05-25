

include(kslicer)

#
# MultiRenderer
#
kslicer_add_config(
    config/slicer/options_comp.json
)

kslicer_add_config(
    config/slicer/options_rq.json
)

#
# SparseDR
#
kslicer_add_config(
    config/slicer/options_dr.json
    TMP_DIFF_RENDER_FIX
)