from external import *
def calibration_line_intervals(y, risk, bootstrap, fold=None, hospitals=None):
    intercept, slope = [], []
    raw = probability_logit(risk)
    for i in draw_rows(len(y), bootstrap, fold, hospitals):
        if np.unique(y[i]).size != 2:
            continue
        intercept.append(offset_intercept(raw[i], y[i].mean()))
        line, _ = logistic_line(raw[i], y[i])
        if line is not None:
            slope.append(line[1])
    return {
        "intercept": interval(intercept, bootstrap["replicates"]),
        "slope": interval(slope, bootstrap["replicates"]),
    }
