'''
Created on Dec 2, 2026
Artificial Neural Network (ANN) using 2D Convolution, Pooling, Tanh activation functions, and Mean Squre Error loss function.
Otherwise known as Convolution Neural Network (CNN) using back-propagation of errors to train the weights and biases.
The task is to classify eight waveforms, each consisting of several sinusoidal signals over several intervals of time.
Display the learning curve and create an AM DSB waveform of the baseband waveforms.  Test the trained ANN with a separate
set of samples and tabulate the results.  The STFT is used to convert the time signal to an image with frequency and time axes.

The PyTorch library was used to build the ANN, along with NumPy, SciPy, and Matplotlib for added support.

@author: Tom Teplick
'''
import torch
from torch import nn
from scipy import signal    
import torch.utils.data as data
import matplotlib.pyplot as plt
import numpy as np
import argparse
import time
import os.path
import random
import math
from datetime import datetime
from scipy.io.wavfile import write

nwaveforms = 8
# number of frequencies in each interval
nfreqs = 10

# number of time intervals for frequency/amplitude selection
nintervals = 7

# encoded target of the nwaveforms, prediction has this size also
noutputs = math.ceil(math.log2(nwaveforms))

# Print input tensor shapes in Sequential layers
class DebugPrint(nn.Module):
    def __init__(self, expected):
        super(DebugPrint, self).__init__()
        self.expected = expected

    def forward(self, x):
        print(f"wanted layer {self.expected},  have {x.shape}")
        return x

# Define ANN model, choose hidden layers and features in each layer
class NeuralNetwork(nn.Module):
    def __init__(self, epochs, conv2dlayers):
        super().__init__()
        self.conv2D_tanh_mse_stack = None
        match conv2dlayers:
            case 1:
                self.conv2D_tanh_mse_stack = nn.Sequential(
                    #DebugPrint("1, Size([1,32,32])"),
                    nn.Conv2d(1, 4, 5),
                    #DebugPrint("2, Size([[4,28,28])"),
                    nn.Tanh(),
                    #DebugPrint("3, Size([4,28,28])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #DebugPrint("4, Size([4,14,14])"),
                    nn.Flatten(start_dim=1),
                    #DebugPrint("5, Size([784])"),
                    # [((32-5)+1)/2]^2 * 4 = 784
                    nn.Linear(784, noutputs),
                    #DebugPrint("6, Size([784,3])"),
                    nn.Tanh())
                    #DebugPrint("7, Size([3])"))
            case 2:           
                self.conv2D_tanh_mse_stack = nn.Sequential(
                    #DebugPrint("1, Size([1,32,32])"),
                    nn.Conv2d(1, 4, 5),
                    #DebugPrint("2, Size([[4,28,28])"),
                    nn.Tanh(),
                    #DebugPrint("3, Size([4,28,28])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #DebugPrint("4, Size([4,14,14])"),
                    nn.Conv2d(4, 8, 3),
                    #DebugPrint("5, Size([8,12,12])"),
                    nn.Tanh(),
                    #DebugPrint("6, Size([8,12,12])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #DebugPrint("7, Size([8,6,6])"),
                    nn.Flatten(start_dim=1),
                    #DebugPrint("8, Size([288])"),
                    # [((14-3)+1)/2]^2 * 8 = 288
                    nn.Linear(288, noutputs),
                    #Debug.Print("9, Size([288,3])"),
                    nn.Tanh())
                    #DebugPrint("10, Size([3])"))
            case 3:
                self.conv2D_tanh_mse_stack = nn.Sequential(
                    #DebugPrint("1, Size([1,32,32])"),
                    nn.Conv2d(1, 4, 5),
                    #DebugPrint("2, Size([[4,28,28])"),
                    nn.Tanh(),
                    #DebugPrint("3, Size([4,28,28])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #DebugPrint("4, Size([4,14,14])"),
                    nn.Conv2d(4, 8, 3),
                    #DebugPrint("5, Size([8,12,12])"),
                    nn.Tanh(),
                    #DebugPrint("6, Size([8,12,12])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #DebugPrint("7, Size([8,6,6])"),
                    nn.Conv2d(8, 16, 3),
                    #DebugPrint("8, Size([16,4,4])"),
                    nn.Tanh(),
                    #DebugPrint("9, Size([16,4,4])"),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    #([(6-3)+1)/2]^2 * 16 = 64
                    #DebugPrint("10, Size([16,2,2])"),
                    nn.Flatten(start_dim=1),
                    #DebugPrint("11, Size([64])"),
                    nn.Linear(64, noutputs),
                    #DebugPrint("12, Size([64,3])"),
                    nn.Tanh())
                    #DebugPrint("13, Size([3])"))
            case _:
                print(f"{conv2dlayers} is not supported: choose (1,2,3)")
        self.loss = torch.zeros(epochs, dtype=torch.float32)
        self.count = torch.zeros(nwaveforms, dtype=torch.int32)
        self.correct = torch.zeros(nwaveforms, dtype=torch.int32)
                                
    def forward(self, x):
        logits = self.conv2D_tanh_mse_stack(x)
        return logits
    
    def createSamples(self, nsamples, imgdim, input_data, target, waveformData, snr):
        # Create the input data and the target
        # block size = 64, 32 frames, 2 sample hop, no padding, 126/64 sec  
        
        # block of waveform samples, Length of the FFT used
        block = 64
        # Time increment in signal samples for sliding window.
        hopTime = 2
        # sample rate = 64 samples/sec
        sr = 64.0
        # sample period in seconds
        ts = 1.0/sr
        
        twoPi = 2.0*np.pi
        
        # calculate gaussian variance from snr: snr=10*log10(sigpwr/noisepwr)
        div = math.pow(10.0, float(snr)/10.0)
                
        # window for the STFT to reduce spectral leakage
        win = signal.windows.hamming(block)
                
        # waveform length in samples
        nwvfmSamples = block + (block//2 - 1)*hopTime
        t = np.arange(nwvfmSamples) * ts
        
        # create the random number generator
        rng = np.random.default_rng()
        
        # number of samples in an interval over which 10 sinusoids are inserted
        nsmpintvl = nwvfmSamples//nintervals
        
        for samp in range(nsamples):
            # randomly select a waveform
            wvform = torch.randint(0, nwaveforms, (1,), dtype=torch.uint8).item()
            # Encode the target to noutputs in (-1,1)
            shift = 0
            for i in range(noutputs):
                if (wvform & 1 << shift) > 0:
                    target[samp][i] = 1
                else:
                    target[samp][i] = -1
                shift += 1
                
            sumwvfrm = np.zeros(nwvfmSamples, dtype=np.float32)  
            
            # start and stop intervals
            start = 0
            stop = start + nsmpintvl
            # loop over the intervals and create the sum of sinusoids in each interval
            for invl in range(nintervals):                
                # signal power in this interval
                sigpwr = 0.0
                # loop over the frequencies
                for f in range(nfreqs):
                    # get the frequency
                    freq = waveformData[wvform][invl][2*f]                
                    # get amplitude
                    ampl = waveformData[wvform][invl][2*f+1]
                    sigpwr += ampl*ampl
                
                    # add the sinusoid to the sum  in the interval start:stop
                    sumwvfrm[start:stop] += ampl*np.sin(twoPi*freq*t[start:stop])
                # calculate standard deviation (sigma) of additive white gaussian noise (AWGN)
                sd = math.sqrt((sigpwr/2.0)/div)
                # generate the gaussian variate
                gauss = rng.normal(loc=0.0, scale=sd, size=nsmpintvl)
                # add the noise to the waveform in this interval
                sumwvfrm[start:stop] + gauss
                start = stop 
                stop += nsmpintvl             
                      
            # Perform the STFT on this waveform + AWGN and assign it to input_data
            SFT = signal.ShortTimeFFT(win, hop=hopTime, fs=sr, mfft=block, scale_to='magnitude')
            aStft = abs(SFT.stft(sumwvfrm))
            input_data[samp, 0] = torch.from_numpy(aStft[0:imgdim,31:31+imgdim])
                
                
    def train_(self, dataloader, loss_fn, optimizer, device, epoch):
        self.train()
        losssum = 0.0
        count = 0
        for (X, y) in dataloader:
            X, y = X.to(device), y.to(device)
            # Compute prediction error
            pred=self.forward(X)
            #print(f"pred.shape={pred.shape}, y.squeeze(1)={y.squeeze(1).shape}")
            loss = loss_fn(pred, y)
            # Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losssum += loss.item()
            count += 1
        # save the loss for learning curve display
        self.loss[epoch] = losssum/count
                    
    def test_(self, dataloader, device):
        self.eval()
        with torch.no_grad():
            for X, y in dataloader:
                X, y = X.to(device), y.to(device)
                pred = self.forward(X)
                # loop over y tensor and determine if pred is equal,
                # count the number of samples for each class
                for i, target in enumerate(y):
                    # decode y and pred to the integer class
                    pwr = 1
                    # true class
                    cls = 0
                    # predicted class
                    predcls = 0
                    for j in range(noutputs):
                        if target[j].item() > 0:
                            cls += pwr
                        # zero is the threshold for -1 and 1 decision
                        if pred[i][j].item() > 0:
                            predcls += pwr
                        pwr *= 2
                        #print(f"{target[j].item()},{pred[i][j]} ", end='')
                    self.count[cls] += 1
                    if cls == predcls:
                        self.correct[cls] += 1
                    #print()    
                        
    def displayTestResults(self):
               
        # show waveform, count, correct, %correct, totals
        # heading
        ttlCorrect = 0
        ttlCount = 0
        sep = 8
        horzBorder = '|' + '-'*sep + '|' + '-'*sep + '|' + '-'*sep + '|' + '-'*sep + '|'
        print(horzBorder)
        print("|{0:8s}|{1:8s}|{2:8s}|{3:8s}|".format("Waveform", "Count", "Correct", "%Correct"))
        print(horzBorder)
        for i, val in enumerate(self.count):
            if val > 0:
                print("|{0:<8d}|{1:<8d}|{2:<8d}|{3:<8d}|".format(i+1, val, self.correct[i], self.correct[i]*100//val))
            else:
                print("|{0:<8d}|{1:<8d}|{2:<8d}|{3:<8d}|".format(i+1, val, self.correct[i], 0))               
            print(horzBorder)
            ttlCount += val
            ttlCorrect += self.correct[i]
        print("|{0:<8s}|{1:<8d}|{2:<8d}|{3:<8d}|".format("Totals", ttlCount, ttlCorrect, round((ttlCorrect/ttlCount*100).item())))
        print(horzBorder)
        
    def createAmWav(self, waveformData):
        # create Amplitude Modulation, Double-Side Band, Modulation Index = 100%, waveform
        # center frequency is 1000 Hz
        # Modulate with the waveforms
        # save to WAV file, double click on it to play on Media Player
        
        # sample rate = 4096 samples/sec
        sr = 4096
        # sample period in seconds = 1/sample rate
        ts = 1.0/sr
        
        twoPi = 2.0*np.pi        
        
        # center frequency in Hz
        fc = 1000.0
        # center frequency in radians/sec
        radSec = 2.0*np.pi*fc
        
        # two second signal
        nSamples = 2*sr
        t = np.arange(nSamples) * ts
        
        nintervalsAmWav = 8
        
        # number of samples in an interval over which 10 sinusoids are inserted
        nsmpintvl = nSamples//nintervalsAmWav
                
        for wvform in range(nwaveforms):
            sumwvfrm = np.zeros(nSamples, dtype=np.float32)
            fcAmpl = 0.0
            fcAmplMax = 0.0
            # start and stop intervals
            start = 0
            stop = start + nsmpintvl
            # loop over the intervals and create the sum of sinusoids in each interval
            for invl in range(nintervals):
                # loop over the frequencies
                for f in range(nfreqs):
                    # get the frequency
                    freq = waveformData[wvform][invl][2*f]                
                    # get amplitude
                    ampl = waveformData[wvform][invl][2*f+1]
                
                    # add the sinusoid to the sum  in the interval start:stop
                    sumwvfrm[start:stop] += ampl*np.sin(twoPi*freq*t[start:stop])
                    fcAmpl += ampl
                start = stop 
                stop += nsmpintvl
                if fcAmpl > fcAmplMax:
                    fcAmplMax = fcAmpl            
                
            # modulate the center frequency with the waveforms
            fc = fcAmplMax*np.cos(radSec*t, dtype=np.float32)
            maxdata = np.max(abs(sumwvfrm*fc))
            ampmod = np.float32(fc*sumwvfrm/maxdata)           
            # save AM waveform to WAV file for listening on Media Player
            write(filename=f"data\\waveform{wvform}.wav", rate=sr, data=ampmod)
        
        
    def  plotWaveformSTFT(self, waveformData):
        # plot the images of the STFT of the waveforms using matplotlib subplots(2,2)
        # plot the time domain of the waveforms
        # show colormaps of the images
        # no gaussian noise
        
        block = 64
        # Time increment in signal samples for sliding window.
        hopTime = 2
        # sample rate = 64 samples/sec
        sr = 64
        # sample period in seconds = 1/sample rate
        ts = 1.0/sr       # sample period in seconds
        
        twoPi = 2.0*np.pi
        
        lnwid = 3
        lnsty = "solid"        
        
        # window for the STFT to reduce spectral leakage
        win = signal.windows.hamming(block)
        
        nwvfmSamples = block + (block//2 - 1)*hopTime
        t = np.arange(nwvfmSamples) * ts
        # number of samples in an interval over which 10 sinusoids are inserted
        nsmpintvl = nwvfmSamples//nintervals
        
        fig, axs = plt.subplots(nrows=4, ncols=2, layout="constrained", figsize=(9.0, 9.5))
        _, axs_t = plt.subplots(nrows=4, ncols=2, layout="constrained", figsize=(9.0, 9.5), sharex='all', sharey='all')
        axs = axs.flatten()
        axs_t = axs_t.flatten()
        
        for wvform in range(nwaveforms):
            sumwvfrm = np.zeros(nwvfmSamples, dtype=np.float32)  
            # start and stop intervals
            start = 0
            stop = start + nsmpintvl
            # loop over the intervals and create the sum of sinusoids in each interval
            for invl in range(nintervals):                
                # loop over the frequencies
                for f in range(nfreqs):
                    # get the frequency
                    freq = waveformData[wvform][invl][2*f]                
                    # get amplitude
                    ampl = waveformData[wvform][invl][2*f+1]
                
                    # add the sinusoid to the sum  in the interval start:stop
                    sumwvfrm[start:stop] += ampl*np.sin(twoPi*freq*t[start:stop])
                start = stop 
                stop += nsmpintvl             
            
            # time domain plots of waveforms
            axs_t[wvform].plot(t, sumwvfrm, linewidth=lnwid, linestyle=lnsty)        
            axs_t[wvform].set_xlabel('time (sec)')
            axs_t[wvform].set_ylabel('Amplitude')
            axs_t[wvform].set_title(f"Waveform {wvform+1}")
                        
            # Perform the STFT on this waveform and add the image to the plot
            SFT = signal.ShortTimeFFT(win, hop=hopTime, fs=sr, mfft=block, scale_to='magnitude')
            aStft = abs(SFT.stft(sumwvfrm))
            axs[wvform].set_title(rf"Waveform {wvform+1} STFT ({SFT.m_num*SFT.T:g}$\,s$ Hamming window)")
            axs[wvform].set_xlabel(f"Time $t$ in seconds ({SFT.p_num(nwvfmSamples)} slices, " +
                           rf"$\Delta t = {SFT.delta_t:g}\,$s)")
            axs[wvform].set_ylabel(f"Freq. $f$ in Hz ({SFT.f_pts} bins, " +
                           rf"$\Delta f = {SFT.delta_f:g}\,$Hz)")
            im = axs[wvform].imshow(aStft, origin='lower', aspect='auto',
                             extent=SFT.extent(nwvfmSamples), cmap='viridis')
            if wvform % 2:
                fig.colorbar(im, ax=axs[wvform], label="Magnitude $|S_x(t, f)|$")
        plt.show(block=True)  
                
    def plotLearningCurve(self):
        # show cross entropy loss per epoch from training the MLP
        _, ax = plt.subplots(1,1)
        x = np.arange(self.loss.size(0), dtype=np.uint32)
        y = self.loss.numpy()
        # line properties: width, style
        lnwid = 3
        lnsty = "solid"
        ax.plot(x, y, linewidth=lnwid, linestyle=lnsty)        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean-Square Error Loss')
        ax.set_title('Learning Curve')
        plt.show(block=True)          
                                          
def runConv2DTanhMSE():
    
    parser = argparse.ArgumentParser(prog='conv2DTanhMSE', description="Convolution Neural Network (Tanh, Mean Square Error Loss) for waveform classification using PyTorch")
    parser.add_argument('epochs', type=int, choices=[100, 200, 500, 1000, 2000, 5000, 10000], help="the number of epochs for training and testing")
    #parser.add_argument('batch_size', type=int, choices=[1, 2, 10, 16, 32, 64], help="the batch size for training and testing")
    parser.add_argument('batch_size', type=int, choices=[1, 2, 10, 16, 32, 64], help="the batch size for training and testing")
    parser.add_argument('learning_rate', type=float, choices=[.001, .002, .01, .02], help="learning rate hyperparameter for training")
    parser.add_argument('momentum', type=float, choices=[.5, .6, .7, .8, .9], help="momentum hyperparameter for training")
    parser.add_argument('convolution2Dlayers', type=int, choices=[1,2,3], help="number of convolution 2D layers")
    parser.add_argument('snr', type=int, choices=[5, 10, 15, 20], help="signal-to-noise ratio using gaussian noise")
    args = parser.parse_args()
    
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")
    
    # seed the random number generators
    torch.manual_seed(int(time.time()))
    np.random.default_rng()
    
    # each epoch consists of batch_size samples which consists of (input,target)
    epochs = args.epochs  #args.epochs
    # number of samples consisting of (input,target)
    batch_size = args.batch_size #args.batch_size
    # learning rate to scale the backpropagation error
    learning_rate = args.learning_rate #args.learning_rate
    # momentum
    momentum = args.momentum    
    # Convolutional 2D layers
    convolution2D_layers = args.convolution2Dlayers 
    
    # signal-to-noise ration (SNR)
    snr = args.snr  
     
    # initialize random number generator
    random.seed()

    # how many samples to generate
    nsamples = epochs*batch_size
    
    # image dimension of STFT
    imgdim = 32
    
    conv2DTanhMSEModel = "data\\conv2DtanhMSE.pth"
    waveformDataFile = "data\\waveformData.txt"
     
    # save frequency and amplitude -> 2*nfreqs      
    waveformData = np.zeros((nwaveforms, nintervals, 2*nfreqs), dtype=np.uint8)
    
    # Set waveform frequencies and amplitudes if data file doesn't exist, otherwise read in the file
    if os.path.exists(waveformDataFile):
        with open(waveformDataFile, mode='r', encoding="utf-8") as fin:
            wvform = 0
            for line in fin:
                items = line.split(' ')
                # loop over the intervals
                start = 0
                for invl in range(nintervals):
                    # loop over parameters
                    for freq in range(nfreqs):
                        waveformData[wvform][invl][2*freq] = int(items[start + 2*freq])
                        waveformData[wvform][invl][2*freq+1] = int(items[start + 2*freq+1])
                    start += 2*nfreqs
                wvform += 1
    else:
        # Each waveform consists of nfreqs frequencies and amplitudes, and each interval has a different set
        freqlo = 5
        freqhi = 25
        amplo = 5
        amphi = 15
        
        with open(waveformDataFile, mode='w', encoding="utf-8") as fout:
            for wvform in range(nwaveforms):
                # loop over the intervals
                for invl in range(nintervals):
                    # select parameters
                    for freq in range(nfreqs):
                        # select frequency               
                        waveformData[wvform][invl][2*freq] = torch.randint(freqlo, freqhi, (1,), dtype = torch.uint8).item()
                        # select amplitude   
                        waveformData[wvform][invl][2*freq+1] = torch.randint(amplo, amphi, (1,), dtype = torch.uint8).item()
                                     
                        # Save the waveform data 
                        print(f"{waveformData[wvform][invl][2*freq]} ", file=fout, end='')
                        print(f"{waveformData[wvform][invl][2*freq+1]} ", file=fout, end='')
                print(file=fout)
                            
    # Input data and the target tensors comprise the samples used to train the ANN
    input_data = torch.empty(nsamples, 1, imgdim, imgdim, dtype=torch.float32)
    target = torch.empty(nsamples, noutputs, dtype=torch.int8)
    
    # create the ANN
    model = NeuralNetwork(epochs, convolution2D_layers).to(device)
    print(f"Model: {model}")    
    
    # Train the model
    
    # create samples from the begin/end properties            
    model.createSamples(nsamples, imgdim, input_data, target, waveformData, snr)
        
    # find max in the input_data
    maxData = torch.max(torch.abs(input_data)).item()
    # Create dataset from sample tensors, normalize the input_data to (0,1]
    dataset = data.TensorDataset(2.0*(input_data/maxData-0.5), target)
    # Create dataloader from dataset
    dataloader = data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Display the waveform's STFT (spectrogram) using matplotlib
    print("Display the waveform's STFT (spectrogram), no additive white Gaussian noise")
    model.plotWaveformSTFT(waveformData)
    
    # Create AM DSB signal using 1000 Hz center frequency, save WAV file
    model.createAmWav(waveformData)
       
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    trainbegin = datetime.now()   
    print(f"Begin training the model: {trainbegin}")
    for t in range(epochs):
        print("*", end='', flush=True)
        model.train_(dataloader, loss_fn, optimizer, device, t)
        if (t+1) % 50 == 0:
            print()
    trainend = datetime.now()
    elapsedtime = trainend-trainbegin
    print(f"\nDone training: {trainend}")
    print(f"Elapsed time: {elapsedtime}")

    # Display Mean Square Error using matplotlib
    print("Display the Mean Square Error Loss")
    model.plotLearningCurve()
    
    torch.save(model.state_dict(), conv2DTanhMSEModel)
    print("Saved PyTorch Model State to %s" % conv2DTanhMSEModel)
                
    # Test the model using different samples
    
    # create samples from the begin/end properties            
    model.createSamples(nsamples, imgdim, input_data, target, waveformData, snr)
    
    # find max in the input_data
    maxData = torch.max(torch.abs(input_data)).item()         
    # Create dataset from sample tensors, normalize the input_data to (0,1]
    dataset = data.TensorDataset(2.0*(input_data/maxData-0.5), target)
    # Create dataloader from dataset
    dataloader = data.DataLoader(dataset, batch_size=batch_size, shuffle=True)    
    
    testbegin = datetime.now()   
    print(f"Begin testing the model: {testbegin}")
    model.test_(dataloader, device)
    testend = datetime.now()
    elapsedtime = testend-testbegin
    print(f"\nDone testing.  {testend}")
    print(f"Elapsed time: {elapsedtime} Test Results:")
        
    # Tabulate and display the test results: class, count, correct, %correct, totals
    model.displayTestResults()
    
if __name__ == '__main__':
    runConv2DTanhMSE()
