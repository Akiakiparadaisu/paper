from latex2mathml.converter import convert as l2m
from mathml2omml import convert as m2o

MNS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def try_conv(label, latex):
    latex = latex.replace(r"\left(", "(").replace(r"\right)", ")")
    latex = latex.replace(r"\boldsymbol", r"\mathbf")
    latex = latex.replace(r"\qquad", r"\quad")
    latex = " ".join(latex.split())
    try:
        omml = m2o(l2m(latex))
        print("OK", label)
        return True
    except Exception as e:
        print("FAIL", label, str(e)[:80])
        return False

known = (
    r"\bar{V}_{\mathrm{known}}(\tau,e) = "
    r"\frac{1}{|\mathcal{I}_{\mathrm{known}}|} "
    r"\sum_{i \in \mathcal{I}_{\mathrm{known}}} V_{i,e}(\tau)"
)
try_conv("original known", known)
try_conv("overline", known.replace(r"\bar{V}", r"\overline{V}"))
try_conv("no abs", known.replace(r"|\mathcal{I}_{\mathrm{known}}|", r"N_{\mathrm{known}}"))
try_conv("both fixes", known.replace(r"\bar{V}", r"\overline{V}").replace(r"|\mathcal{I}_{\mathrm{known}}|", r"N_{\mathrm{known}}"))

full = known + r", \quad " + known.replace("known", "pseudo").replace("known", "pseudo")
try_conv("full with quad split", full)

delta = r"\Delta V(\tau,e)=\bar{V}_{\mathrm{known}}(\tau,e)-\bar{V}_{\mathrm{pseudo}}(\tau,e)"
try_conv("delta bar", delta)
try_conv("delta overline", delta.replace(r"\bar{V}", r"\overline{V}"))
