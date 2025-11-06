#!/usr/bin/env python3

#pca2 pca with mean subtraction

import sys
import numpy as np

def main():
    # Check command-line arguments
    if len(sys.argv) != 3:
        print("Usage: python3 pca2.py inputfile outputfile")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]

    # Load data from the input file
    data = np.loadtxt(inputfile, delimiter=',')

    # Compute the mean of the data
    mean_vector = np.mean(data, axis=0)

    # Center the data by subtracting the mean
    centered_data = data - mean_vector

    # Compute the covariance matrix
    # Covariance matrix C = (X_centered^T X_centered) / n
    covariance_matrix = np.dot(centered_data.T, centered_data) / centered_data.shape[0]

    # Compute eigenvalues and eigenvectors of the covariance matrix
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

    # Sort the eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    principal_components = eigenvectors[:, idx[:2]]

    # Project the centered data onto the top 2 principal components
    projected_data = np.dot(centered_data, principal_components)

    # Save the projected data to the output file
    np.savetxt(outputfile, projected_data, delimiter=',')

if __name__ == "__main__":
    main()
