import pandas as pd


def write_text(path: str, content: str):
    with open(path, "w") as f:
        f.write(content)


def write_mean_abundance(path: str, mean_abundance):
    with open(path, "w") as f:
        for i, value in enumerate(mean_abundance):
            f.write(f"Endmember {i+1}: {value}\n")


def write_endmember_spectra(save_path: str, wavelengths, E):
    """E: (n_bands, n_endmembers). Writes one CSV per endmember to
    <save_path>/endmember_<i>.csv with columns wavelength,reflectance, so
    each can be reused as a reference spectrum elsewhere."""
    for i in range(E.shape[1]):
        df = pd.DataFrame({"wavelength": wavelengths, "reflectance": E[:, i]})
        df.to_csv(f"{save_path}endmember_{i+1}.csv", index=False)
