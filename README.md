
<h3>PyTorch Neural Network Classification using Convolutional 2D Layers, Tanh Activation Functions, Pooling, Stochastic Gradient Descent (SGD), and Mean-Square Error Loss</h3>
<p>
This program classifies eight multi-sinusoid waveforms.  Each waveform has ten sinsuoids of different frequency (5Hz to 25Hz) and amplitude.  Each waveform is about two seconds in duration and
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
triple-output of values in (-1,1) encoded target.  The user can specifiy the number of epochs.  The batch size choices are [1, 2, 10, 16, 32, 64].
The user can also specify the learning rate and momentum hyperparameters.
After the network is trained, the Mean Square Error Loss per epoch is displayed.  The testing phase follows the training.  A different set of samples is presented to
the neural network.  The number of sample inputs for each class and the number of correct decisions is recorded.  The test results for each class and the totals 
are shown in a table.  The activation function used for each feature map layer is the hyperbolic tangent function, tanh(x).  The Mean-square Error Loss function is used to determine
the output error and backpropagation is used to distribute the error to previous-layer weights and biases using partial derivatives and the chain rule of 
Differential Calculus.  PyTorch handles all this transparently to the user with Tensors and Autograd.  The Mean-Square error is calculated by taking the sum of the squared
differences between the predicted output and the  encoded 3-output target.  Again this is 
done under the covers; the library handles all the details.  The user can set the signal-to-noise ratio (SNR) to one of four values.  The SNR is calculated as
</p>
<img width="618" height="67" alt="image" src="https://github.com/user-attachments/assets/9a41d109-4c4f-48b1-b01f-f66ee3e8c66c" />
<p>
The architecture consists of the 32x32 input image, 1-3 2D convolutional layers using 3x3 and 5x5 kernels, Tanh, Max Pooling layers using 2x2 subsample, flattening the last layer of Feature Maps
to a linear array, a fully-connected Linear layer, and the size 3 output layer.  The three different size convolutional layers are illustrated in the diagrams below.  Since the waveform frequencies
are too low to be heard, a 1000 Hz sinusoid was modulated by the waveforms producing a double sideband AM waveform.  It was sampled at 4096 samples/sec for two seconds and saved as a WAV file.
These files can be heard on a Media Player.
</p>
<p>
This program uses PyTorch (without a GPU or CUDA), Python 3.13, SciPy, Matplotlib, and NumPy.
</p>
<img width="896" height="254" alt="PytorchConv2DTanhMSE3layer" src="https://github.com/user-attachments/assets/dfcf0aea-3f9f-48ca-933e-91d2b0f1c0c2" />
<img width="756" height="254" alt="PytorchConv2DTanhMSE2layer" src="https://github.com/user-attachments/assets/7d7e32bb-4710-4078-b894-18a4f13648b8" />
<img width="580" height="254" alt="PytorchConv2DTanhMSE1layer" src="https://github.com/user-attachments/assets/4a1d5961-f14a-43ef-8186-048c0001522c" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchWaveformClassifyTanhMSE\Classify>conv2DTanhMSE.py -h
usage: conv2DTanhMSE [-h] {100,200,500,1000,2000,5000,10000} {1} {0.001,0.002,0.01,0.02} {0.5,0.6,0.7,0.8,0.9} {1,2,3} {5,10,15,20}

Convolution Neural Network (Tanh, Mean Square Error Loss) for waveform classification using PyTorch

positional arguments:
  {100,200,500,1000,2000,5000,10000}
                        the number of epochs for training and testing
  {[1, 2, 10, 16, 32, 64]}                   the batch size for training and testing
  {0.001,0.002,0.01,0.02}
                        learning rate hyperparameter for training
  {0.5,0.6,0.7,0.8,0.9}
                        momentum hyperparameter for training
  {1,2,3}               number of convolution 2D layers
  {5,10,15,20}          signal-to-noise ratio using gaussian noise

options:
  -h, --help            show this help message and exit  
</pre>

<h4>Waveform Time Domain Plots, 10 sinusoids, 64 samples/sec</h4>
<img width="898" height="1025" alt="image" src="https://github.com/user-attachments/assets/9a49002d-7ad8-48c4-a528-8458823e10c5" />
<h4>Waveform Short-Time Fourier Transform (STFT), 64 samples/sec</h4>
<img width="892" height="1017" alt="image" src="https://github.com/user-attachments/assets/99120d61-8c12-497e-8e3f-d58eafe848e5" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchWaveformClassifyTanhMSE\Classify>conv2DTanhMSE.py 100 1 .001 .5 3 10
Using cpu device
Model: NeuralNetwork(
  (conv2D_tanh_mse_stack): Sequential(
    (0): Conv2d(1, 4, kernel_size=(5, 5), stride=(1, 1))
    (1): Tanh()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(4, 8, kernel_size=(3, 3), stride=(1, 1))
    (4): Tanh()
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 1))
    (7): Tanh()
    (8): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (9): Flatten(start_dim=0, end_dim=-1)
    (10): Linear(in_features=64, out_features=3, bias=True)
    (11): Tanh()
  )
)
Display the waveform's STFT (spectrogram), no additive white Gaussian noise
Begin training the model: 2026-12-06 15:55:38.216912
**************************************************
**************************************************

Done training: 2026-12-06 15:56:08.377061
Elapsed time: 0:00:30.160149
Display the Mean Square Error Loss
Saved PyTorch Model State to data\conv2DtanhMSE.pth
Begin testing the model: 2026-12-06 15:57:35.087693

Done testing.  2026-12-06 15:57:35.142842
Elapsed time: 0:00:00.055149 Test Results:
|--------|--------|--------|--------|
|Waveform|Count   |Correct |%Correct|
|--------|--------|--------|--------|
|1       |13      |13      |100     |
|--------|--------|--------|--------|
|2       |24      |24      |100     |
|--------|--------|--------|--------|
|3       |4       |4       |100     |
|--------|--------|--------|--------|
|4       |15      |15      |100     |
|--------|--------|--------|--------|
|5       |10      |10      |100     |
|--------|--------|--------|--------|
|6       |15      |15      |100     |
|--------|--------|--------|--------|
|7       |16      |16      |100     |
|--------|--------|--------|--------|
|8       |3       |3       |100     |
|--------|--------|--------|--------|
|Totals  |100     |100     |100     |
|--------|--------|--------|--------|
</pre>
<h4>Learning Curve, Three Convolutional 2D layers, SNR=10dB, Three Pooling layers, One fully-connected Linear Layer</h4>
<img width="633" height="550" alt="image" src="https://github.com/user-attachments/assets/bf550b00-cedb-4d49-9eda-7d5f35fda915" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchWaveformClassifyTanhMSE\Classify>conv2DTanhMSE.py 100 1 .001 .5 2 10
Using cpu device
Model: NeuralNetwork(
  (conv2D_tanh_mse_stack): Sequential(
    (0): Conv2d(1, 4, kernel_size=(5, 5), stride=(1, 1))
    (1): Tanh()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(4, 8, kernel_size=(3, 3), stride=(1, 1))
    (4): Tanh()
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Flatten(start_dim=0, end_dim=-1)
    (7): Linear(in_features=288, out_features=3, bias=True)
    (8): Tanh()
  )
)
Display the waveform's STFT (spectrogram), no additive white Gaussian noise
Begin training the model: 2026-12-06 16:00:25.603302
**************************************************
**************************************************

Done training: 2026-12-06 16:01:00.633788
Elapsed time: 0:00:35.030486
Display the Mean Square Error Loss
Saved PyTorch Model State to data\conv2DtanhMSE.pth
Begin testing the model: 2026-12-06 16:01:43.952119

Done testing.  2026-12-06 16:01:44.025330
Elapsed time: 0:00:00.073211 Test Results:
|--------|--------|--------|--------|
|Waveform|Count   |Correct |%Correct|
|--------|--------|--------|--------|
|1       |14      |14      |100     |
|--------|--------|--------|--------|
|2       |11      |11      |100     |
|--------|--------|--------|--------|
|3       |12      |12      |100     |
|--------|--------|--------|--------|
|4       |11      |11      |100     |
|--------|--------|--------|--------|
|5       |16      |16      |100     |
|--------|--------|--------|--------|
|6       |15      |15      |100     |
|--------|--------|--------|--------|
|7       |10      |10      |100     |
|--------|--------|--------|--------|
|8       |11      |11      |100     |
|--------|--------|--------|--------|
|Totals  |100     |100     |100     |
|--------|--------|--------|--------|  
</pre>

<h4>Learning Curve, Two Convolutional 2D layers, SNR=10dB, Two Pooling layers, One fully-connected Linear Layer</h4>
<img width="635" height="550" alt="image" src="https://github.com/user-attachments/assets/25f8c8b1-885a-4982-9274-be77677018c6" />
<pre>
C:\Users\Thoma\eclipse-workspace\PyTorchWaveformClassifyTanhMSE\Classify>conv2DTanhMSE.py 100 1 .001 .5 1 10
Using cpu device
Model: NeuralNetwork(
  (conv2D_tanh_mse_stack): Sequential(
    (0): Conv2d(1, 4, kernel_size=(5, 5), stride=(1, 1))
    (1): Tanh()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Flatten(start_dim=0, end_dim=-1)
    (4): Linear(in_features=784, out_features=3, bias=True)
    (5): Tanh()
  )
)
Display the waveform's STFT (spectrogram), no additive white Gaussian noise
Begin training the model: 2026-12-06 16:04:46.034406
**************************************************
**************************************************

Done training: 2026-12-06 16:05:03.561019
Elapsed time: 0:00:17.526613
Display the Mean Square Error Loss
Saved PyTorch Model State to data\conv2DtanhMSE.pth
Begin testing the model: 2026-12-06 16:05:41.658307

Done testing.  2026-12-06 16:05:41.726050
Elapsed time: 0:00:00.067743 Test Results:
|--------|--------|--------|--------|
|Waveform|Count   |Correct |%Correct|
|--------|--------|--------|--------|
|1       |11      |11      |100     |
|--------|--------|--------|--------|
|2       |13      |13      |100     |
|--------|--------|--------|--------|
|3       |16      |16      |100     |
|--------|--------|--------|--------|
|4       |12      |12      |100     |
|--------|--------|--------|--------|
|5       |10      |10      |100     |
|--------|--------|--------|--------|
|6       |13      |13      |100     |
|--------|--------|--------|--------|
|7       |14      |14      |100     |
|--------|--------|--------|--------|
|8       |11      |11      |100     |
|--------|--------|--------|--------|
|Totals  |100     |100     |100     |
|--------|--------|--------|--------|  
</pre>
<h4>Learning Curve, One Convolutional 2D layer, SNR=10dB, One Pooling layer, One fully-connected Linear Layer</h4>
<img width="636" height="551" alt="image" src="https://github.com/user-attachments/assets/3a42534f-0025-495d-b99a-e4f938a16e7c" />
