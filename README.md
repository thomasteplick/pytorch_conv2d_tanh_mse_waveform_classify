
<h3>PyTorch Neural Network Classification using Convolutional 2D Layers, Tanh Activation Functions, Pooling, Stochastic Gradient Descent (SGD), and Mean-Square Error Loss</h3>
<p>
This program classifies eight multi-sinusoid waveforms.  Each waveform has ten sinsuoids of different frequency and amplitude.  Each waveform is about two seconds in duration and
consists of seven 18-sample intervals producing 126 samples in a waveform.  Each interval has a different set of ten sinusoids.
This summation of sinuoids is used as the input to a Short-Time Fourier Transform (STFT) implemented with the FFT algorithm.  The sample rate of the 
waveforms is 64 samples/sec producing the Nyquist frequency of 32 Hz.  There are 32 time-slices of the waveforms using a hop interval of 2 samples (1/32 sec).  The 64 samples of 
each 64-sample block are windowed with the Hamming function.  The 32 frequency bins and 32 time slices represent the input image fed to the neural network.  The image is 
normalized by dividing the input by the maximum of the 32x32 image, subtracting 0.5, and multiplying that by two, which produces a floating point number in [-1.0,1.0].
</p>
<img width="219" height="57" alt="image" src="https://github.com/user-attachments/assets/dedc4a01-dca3-48a7-9a5c-170bf971c117" />
<p>
The target or label is encoded to three outputs with class1 = (-1,-1,-1), class2 = (-1,-1,1), class3 = (-1,1,-1), ..., and class8 = (1,1,1).  This corresponds to the 
the limits of the hyperbolic tangent function, tanh(x), which has limits of -1 and 1 and is linear near 0.   It is also has a derivative which is a requirement for backpropagation.
The user can specify 1, 2, or 3 convolutional layers.  So the input samples consist of a 32x32 image of the STFT and the 
triple-output of values in (-1,1) encoded target.  The user can specifiy the number of epochs.  The batch size is fixed at one.  The user can also specify the learning rate and momentum hyperparameters.
After the network is trained, the Mean Square Error Loss per epoch is displayed.  The testing phase follows the training.  A different set of samples is presented to
the neural network.  The number of sample inputs for each class and the number of correct decisions is recorded.  The test results for each class and the totals 
are shown in a table.  The activation function used for each feature map layer is the hyperbolic tangent function, tanh(x).  The Mean-square Error Loss function is used to determine
the output error and backpropagation is used to distribute the error to previous-layer weights and biases using partial derivatives and the chain rule of 
Differential Calculus.  PyTorch handles all this transparently to the user with Tensors and Autograd.  The Mean-Square error is calculated by taking the sum of the squared
differences between the predicted output and the  encoded 3-output target.  Again this is 
done under the covers; the library handles all the details.  The user can set the signal-to-noise ratio (SNR) to one of four values.  The SNR is calculated as
</p>
<img width="603" height="65" alt="image" src="https://github.com/user-attachments/assets/d253fbc4-bfab-4fb9-96ad-f243c9d58039" />
<p>
The architecture consists of the 32x32 input image, 1-3 2D convolutional layers using 3x3 and 5x5 kernels, Tanh, Max Pooling layers using 2x2 subsample, flattening the last layer of Feature Maps
to a linear array, a fully-connected Linear layer, and the size 3 output layer.  The three different size convolutional layers are illustrated in the diagrams below.
</p>
<p>
This program uses PyTorch (without a GPU or CUDA), Python 3.13, SciPy, Matplotlib, and NumPy.
</p>
<img width="896" height="254" alt="PytorchConv2DTanhMSE3layer" src="https://github.com/user-attachments/assets/dfcf0aea-3f9f-48ca-933e-91d2b0f1c0c2" />
<img width="756" height="254" alt="PytorchConv2DTanhMSE2layer" src="https://github.com/user-attachments/assets/7d7e32bb-4710-4078-b894-18a4f13648b8" />
<img width="580" height="254" alt="PytorchConv2DTanhMSE1layer" src="https://github.com/user-attachments/assets/4a1d5961-f14a-43ef-8186-048c0001522c" />
<pre>
</pre>

<h4>Waveform Time Domain Plots, 10 sinusoids, 64 samples/sec</h4>
<h4>Waveform Short-Time Fourier Transform (STFT), 64 samples/sec</h4>

<pre>
</pre>

<h4>Lerning Curve, Three Convolutional 2D layers, SNR=10dB, Three Pooling layers, One fully-connected Linear Layer</h4>

<pre>
</pre>

<h4>Learning Curve, Two Convolutional 2D layers, SNR=10dB, Two Pooling layers, One fully-connected Linear Layer</h4>

<pre>
</pre>

<h4>Learning Curve, One Convolutional 2D layer, SNR=10dB, One Pooling layer, One fully-connected Linear Layer</h4>


<pre>
</pre>

<h4>Waveform Time Domain Plots, 10 sinusoids, 64 samples/sec</h4>
<h4>Waveform Short-Time Fourier Transform (STFT), 64 samples/sec</h4>

<pre>
</pre>

<h4>Lerning Curve, Three Convolutional 2D layers, SNR=10dB, Three Pooling layers, One fully-connected Linear Layer</h4>

<pre>
</pre>

<h4>Learning Curve, Two Convolutional 2D layers, SNR=10dB, Two Pooling layers, One fully-connected Linear Layer</h4>

<pre>
</pre>

<h4>Learning Curve, One Convolutional 2D layer, SNR=10dB, One Pooling layer, One fully-connected Linear Layer</h4>
