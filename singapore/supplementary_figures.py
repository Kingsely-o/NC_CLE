"""Draw current SI figures from separately supplied full derived tables.

Fig.S2 requires external road geometry and raw observations; see paper_visuals.
Fig.S3 uses frozen model-order sensitivity results rather than refitting K.
"""
import shutil

from cle import paths
from figures import fig_state_separation
from singapore import figS1_descriptor_correlation, figS3_model_order
from singapore import figS5_network_calibration


def main() -> None:
    paths.ensure(paths.FIG_DIR)
    figS1_descriptor_correlation.main()
    figS3_model_order.OUT.mkdir(parents=True, exist_ok=True)
    figS3_model_order.fig_model_order()
    fig_state_separation.main()
    for extension in ("pdf", "png"):
        shutil.copyfile(paths.FIG_DIR / f"state_separation.{extension}",
                        paths.FIG_DIR / f"figS4_state_separation.{extension}")
    figS5_network_calibration.main()


if __name__ == "__main__":
    main()
