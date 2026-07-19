def calibrate(raw, dark, white):
    hcube = (raw - dark) / (white - dark)
    return hcube
