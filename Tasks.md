Task 1:
Dataset Preparation: Use the vanilla MNIST dataset for this purpose. Rotate every sample in steps of 30 degrees and store them in a data format of your choice. Only use the digits 1 and 2 from the dataset if the computational budget is limited.
Latent Space Creation: Build an Variational Auto-Encoder of your choice and train it using the dataset prepared in the previous step.

Task 2:
Supervised Symmetry Discovery: On the latent space using a MLP and by simply rotating the samples in steps of 30 degrees learn the transform (using MLP on the latent space) that maps every vector to a rotated version of it in the image space.

Task 3:
Unsupervised Symmetry Discovery: Using the latent space now and referring to the work in paper, discover the symmetries in the MNIST dataset created earlier that preserve the logit. Rotation should be one of the discovered symmetries.
Bonus Task [Very Hard] :
Rotation Invariant Network: Build a rotation invariant network using the discovered symmetries earlier. We discourage the contributor from spending too much time on this task given its difficulty.