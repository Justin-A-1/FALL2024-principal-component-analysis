#!/usr/bin/env python3

#mds on exponentially scaled distances

import sys
import numpy as np

def main():
    # Check command-line arguments
    if len(sys.argv) != 4:
        print("Usage: python3 mds.py inputfile outputfile alpha")
        sys.exit(1)

    inputfile = sys.argv[1]
    outputfile = sys.argv[2]
    alpha = float(sys.argv[3])

    # Load data from the input file
    data = np.loadtxt(inputfile, delimiter=',')

    n_samples = data.shape[0]

    # Compute the pairwise Euclidean distances
    distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            diff = data[i] - data[j]
            distances[i, j] = np.linalg.norm(diff)

    # Apply exponential scaling with parameter alpha
    distances = distances ** alpha

    # Perform Classical Multidimensional Scaling (MDS)
    # Step 1: Compute the squared distances
    D_squared = distances ** 2

    # Step 2: Double center the distance matrix
    J = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
    B = -0.5 * J.dot(D_squared).dot(J)

    # Step 3: Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(B)

    # Step 4: Select the top 2 eigenvectors corresponding to the largest eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    top_eigenvalues = eigenvalues[idx[:2]]
    top_eigenvectors = eigenvectors[:, idx[:2]]

    # Step 5: Compute the coordinates using the positive eigenvalues
    # Coordinates X = E * Lambda^(1/2)
    L_sqrt = np.sqrt(np.diag(top_eigenvalues))
    projected_data = np.dot(top_eigenvectors, L_sqrt)

    # Save the projected data to the output file
    np.savetxt(outputfile, projected_data, delimiter=',')

if __name__ == "__main__":
    main()
