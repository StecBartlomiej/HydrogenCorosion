def write_text(path: str, content: str):
    with open(path, "w") as f:
        f.write(content)


def write_mean_abundance(path: str, mean_abundance):
    with open(path, "w") as f:
        for i, value in enumerate(mean_abundance):
            f.write(f"Endmember {i+1}: {value}\n")
