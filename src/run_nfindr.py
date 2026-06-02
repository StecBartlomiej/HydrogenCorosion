import matplotlib.pyplot as plt
import numpy as np

import hsi
import spectral.io.envi as envi
from pysptools.eea import NFINDR
from pysptools.noise import MNF, SavitzkyGolay
import pysptools.detection as detect
import pysptools.distance as distance
from pysptools.abundance_maps import FCLS
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
import os
from skimage.restoration import denoise_tv_chambolle

import dataset as ds
from img_ref_dataset import DataLoader as ImgRefDataset

import pandas as pd




if __name__ == '__main__':
    img_ref_dataset = ImgRefDataset()
    
    # TODO: add ref spectra from libs
    # ref_array = hsi.reference_spectra()
    #
    # img_ref_y = savgol_filter(
    #     img_ref_y,
    #     window_length=21,
    #     polyorder=2,
    #     deriv=1,
    #     axis=0
    #     )
    

    # for ele in ref_array:
    #     ele.y = savgol_filter( # type: ignore
    #         ele.y,
    #         window_length=21,
    #         polyorder=2,
    #         deriv=1,
    #         axis=0
    #         )

    main_folder = "output/wp_savgol_nfindr_23E/"
    os.makedirs(main_folder, exist_ok=True)

    # for i in range(3):
    #     plt.plot(img_ref_spectra.iloc[:, 0], img_ref_y[:, i], label=img_ref_name[i]) # type: ignore
    # for ele in ref_array:
    #     plt.plot(ele.x, ele.y, '--', label=ele.name)
    # plt.legend(loc='best')
    # plt.xlim([900, 1700])
    # plt.savefig(main_folder + "comparasion", bbox_inches='tight')
    # plt.close()



    data_loader = ds.DataLoader()

    for name, label in data_loader.iter_samples():
        hcube = data_loader.load_cube(name)
        wavelengths = data_loader.get_wavelengths(name)

        print(name)
        save_path = main_folder + name + "/"
        os.makedirs(save_path, exist_ok=True)

        SHOW_FUNC = lambda x: (plt.savefig(save_path + x, bbox_inches='tight'), plt.close())

        # Change endmembers 
        N_ENDMEMBERS = 2 if label == ds.Label.P else 3
        N_MNF = N_ENDMEMBERS - 1


        img = hsi.false_color(hcube)
        plt.imshow(img)
        SHOW_FUNC("PCA_false_color.png")

        print(hcube.shape)

        # Smoothing
        hcube = savgol_filter(
            hcube,
            window_length=21,
            polyorder=2,
            deriv=1,
            axis=2
            )
        # hcube = denoise_tv_chambolle(
        #     hcube,
        #     weight=0.01,
        #     channel_axis=None
        # )

        # mnf transform
        # mnf_transform = MNF()
        # _ = mnf_transform.apply(hcube)
        # hcube_mnf = mnf_transform.get_components(N_MNF)
        # mnf_transform.plot_components(save_path, N_MNF, 'viridis')

        # nfindr = NFINDR()
        # E = nfindr.extract(hcube, N_ENDMEMBERS, hcube_mnf, 1000, True, True).T
        # nfindr.display()


        # mu = np.mean(hcube, axis=(0, 1), keepdims=True)
        # hcube = hcube - mu
        # print(mu.shape)

        nfindr = NFINDR()
        E = nfindr.extract(hcube, N_ENDMEMBERS).T
        nfindr.plot(save_path, None, "endmembers")

        # SAD 
        # sad_distance = ""
        # for i in range(N_ENDMEMBERS):
        #     for ele in ref_array:
        #         f = interp1d(ele.x, ele.y, kind='cubic', fill_value='extrapolate') # type: ignore
        #         y = f(wavelengths)
        #         sad_distance += f"Endmember {i+1} to {ele.name}: {np.degrees(distance.SAM(E[:, i], y)):.3}\n"
        #
        # with open(save_path + "sad_distance.txt", "w") as f:
        #     f.write(sad_distance)
        # print(sad_distance)

        #
        # for i in range(0, N_ENDMEMBERS):
        #     plt.plot(wavelengths, E[:, i], label=f"{i+1}")
        # for ele in ref_array:
        #     plt.plot(ele.x, ele.y, '--', label=ele.name)
        # plt.legend(loc='best')
        # plt.xlim([900, 1700])
        # SHOW_FUNC("endmembers_to_reference_spectrum.png")

        for i in range(0, N_ENDMEMBERS):
            plt.plot(wavelengths, E[:, i], label=f"{i+1}")
        for ref_sample in img_ref_dataset.iter_samples():
            plt.plot(ref_sample.x, ref_sample.y, '--', label=ref_sample.name) # type: ignore
        plt.legend(loc='best')
        plt.xlim([900, 1700])
        SHOW_FUNC("endmembers_to_img_reference_spectrum.png")



        for i in range(0, N_ENDMEMBERS):
            plt.plot(wavelengths, E[:, i], label=f"{i+1}")
        plt.legend(loc='best')
        plt.xlim([900, 1700])
        SHOW_FUNC("img_reference_spectrum.png")

        for ref_sample in img_ref_dataset.iter_samples():
            plt.plot(ref_sample.x, ref_sample.y, '--', label=ref_sample.name) # type: ignore
        plt.legend(loc='best')
        plt.xlim([900, 1700])
        SHOW_FUNC("endmembers_spectrum.png")

        # SAD distance for img re
        sad_distance = ""
        l2_distance = ""
        for i in range(N_ENDMEMBERS):
            for ref_sample in img_ref_dataset.iter_samples():
                sad_distance += f"Endmember {i+1} to {ref_sample.name}: {np.degrees(distance.SAM(E[:, i], ref_sample.y)):.3}\n"
                l2_distance += f"Endmember {i+1} to {ref_sample.name}: {np.linalg.norm(E[:, i] - ref_sample.y)}\n"

        with open(save_path + "sad_distance_img_ref.txt", "w") as f:
            f.write(sad_distance)
        with open(save_path + "l2_distance_img_ref.txt", "w") as f:
            f.write(l2_distance)



        # # SAD Distance from ref
        # fcls = FCLS()
        # print(ref_y.shape)
        # fcls.map(hcube, ref_y.T)
        # fcls.plot(save_path, None, 'none', 'viridis', None, 'reference_spectra')

        print(E.shape)
        fcls = FCLS()
        maps = fcls.map(hcube, E.T)
        fcls.plot(save_path, None, 'none', 'viridis', None, 'endmembers_spectra')

        # count material presence
        mean_abundance = np.mean(maps, axis=(0, 1))

        with open(save_path + "mean_abundance_result.txt", "w") as file:
            for i in range(N_ENDMEMBERS):
                file.write(f"Endmember {i+1}: {mean_abundance[i]}\n")


        # X = hcube.reshape(-1, ds.BANDS) # type: ignore
        # if N_ENDMEMBERS <= 3:
        #     pca2d = PCA(n_components=2, random_state=1234)
        #     x2d = pca2d.fit_transform(X)
        #
        #     e2d = pca2d.transform(E.T)
        #
        #     plt.scatter(x2d[:, 0], x2d[:, 1], c='blue', s=40)
        #     plt.scatter(e2d[:, 0], e2d[:, 1], c='red', marker='X', s=200, alpha=0.8)
        #     plt.title("PCA 2D")
        #     plt.xlabel("PC1")
        #     plt.ylabel("PC2")
        #     SHOW_FUNC('PCA 2D')
        #
        #     r2d = pca2d.transform(img_ref_y.T)
        #     plt.scatter(x2d[:, 0], x2d[:, 1], c='blue', s=40)
        #     plt.scatter(e2d[:, 0], e2d[:, 1], c='red', marker='X', s=150, alpha=0.8)
        #     plt.scatter(r2d[:, 0], r2d[:, 1], c='green', marker='*', s=200)
        #     plt.title("PCA 2D")
        #     plt.xlabel("PC1")
        #     plt.ylabel("PC2")
        #     SHOW_FUNC("ref_endmembers_to_reference_spectrum")

