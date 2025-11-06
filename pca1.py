#!/usr/bin/env python3

#pca1 pca without subtracting the mean

import sys
import numpy as np

def main():
    # Check command-line arguments
    if len(sys.argv) != 3:
        print("Usage: python3 pca1.py inputfile outputfile")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]

    # Load data from the input file
    data = np.loadtxt(inputfile, delimiter=',')

    # Number of data points and features
    n_samples, n_features = data.shape

    # Compute the covariance matrix without subtracting the mean
    # Covariance matrix C = (X^T X) / n
    covariance_matrix = np.dot(data.T, data) / n_samples

    # Compute eigenvalues and eigenvectors of the covariance matrix
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

    # Sort the eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    principal_components = eigenvectors[:, idx[:2]]

    # Project the data onto the top 2 principal components
    projected_data = np.dot(data, principal_components)

    # Save the projected data to the output file
    np.savetxt(outputfile, projected_data, delimiter=',')

if __name__ == "__main__":
    main()
