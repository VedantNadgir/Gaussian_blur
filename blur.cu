#include <device_launch_parameters.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

using namespace cv;
using namespace std;

//This is a trick to stop IDEs like Visual Studio (IntelliSense) from complaining about missing 
//CUDA-specific keywords when parsing .cu files.
#pragma once
#ifdef __INTELLISENSE__
	void __syncthreads();
#endif

//MAX_KERNEL_WIDTH: Maximum size of the Gaussian kernel (21x21 kernel = 441 elements).
//__constant__: Declares GPU constant memory — faster access and same across all threads.
//K: Stores the kernel coefficients (weights).
#define MAX_KERNEL_WIDTH 441
__constant__ double K[MAX_KERNEL_WIDTH];

//CUDA kernel, it performs the image convolution
__global__
void gaussian(double* In, double* out, int kDim, int inWidth, int outWidth, int outHeight){
    extern __shared__ double loadIn[];
    // trueDim is tile dimension without halo cells
    int trueDimX = blockDim.x - (kDim - 1);
    int trueDimY = blockDim.y - (kDim - 1);

    // trueDim used in place of blockDim so Grid step/stride does not consider halo cells
	int col = (blockIdx.x * trueDimX) + threadIdx.x;
	int row = (blockIdx.y * trueDimY) + threadIdx.y;

    if (col < outWidth && row < outHeight) { // Filter out-of-bounds threads
        // Load input tile into shared memory for the block
		loadIn[threadIdx.y * blockDim.x + threadIdx.x] = In[row * inWidth + col];
		__syncthreads();
		if (threadIdx.y < trueDimY && threadIdx.x < trueDimX) { // Filter extra threads used for halo cells
			double acc = 0;
			for (int i = 0; i < kDim; ++i)
				for (int j = 0; j < kDim; ++j)
					acc += loadIn[(threadIdx.y + i) * blockDim.x + (threadIdx.x + j)] * K[(i * kDim) + j];
			out[row * inWidth + col] = acc;
		}
	} else{
		loadIn[threadIdx.y * blockDim.x + threadIdx.x] = 0.0;
    }
}
// This function takes a linearized matrix in the form of a vector and
// calculates elements according to the 2D Gaussian distribution
__host__
void generateGaussian(vector<double> & K, int dim, int radius) {
	double stdev = 1.0;
	double pi = 355.0 / 113.0;
	double constant = 1.0 / (2.0 * pi * pow(stdev, 2));

	for (int i = -radius; i < radius + 1; ++i){
        for (int j = -radius; j < radius + 1; ++j){
			K[(i + radius) * dim + (j + radius)] = constant * (1 / exp((pow(i, 2) + pow(j, 2)) / (2 * pow(stdev, 2))));
        }
    }
}
// Catches errors returned from CUDA functions
__host__
void errCatch(cudaError_t err) {
	if (err != cudaSuccess) {
		cout << cudaGetErrorString(err) << endl;
		exit(EXIT_FAILURE);
	}
}
// Returns the size in bytes of any type of vector
template<typename T>
size_t vBytes(const std::vector<T> & v) {
	return sizeof(T)* v.size();
}
//Blurring per Channels
void blurChannel(const Mat& input, Mat& output, int kDim) {
    vector<double> hIn, hKernel, hOut;         // Host (CPU) side input, kernel, and output image
    double* dIn, * dOut;                       // Device (GPU) pointers
    int inCols = input.cols, inRows = input.rows;
    int kRadius = floor(kDim / 2.0);
    int outCols = inCols - (kDim - 1), outRows = inRows - (kDim - 1); // Output image dimensions
    int max = 0;                               // Used to normalize image later
    double bw = 8;                             // Block width for CUDA kernel (tile size)
    hIn.assign(input.data, input.data + input.total());
    hOut.resize(inCols * inRows, 0);
    hKernel.resize(kDim * kDim);
    generateGaussian(hKernel, kDim, kRadius);

    errCatch(cudaMalloc((void**)& dIn, vBytes(hIn)));
    errCatch(cudaMemcpy(dIn, hIn.data(), vBytes(hIn), cudaMemcpyHostToDevice));
    errCatch(cudaMalloc((void**)& dOut, vBytes(hOut)));
    errCatch(cudaMemcpyToSymbol(K, hKernel.data(), vBytes(hKernel)));

    int bwHalo = bw + (kDim - 1);
    dim3 dimBlock(bwHalo, bwHalo);
    dim3 dimGrid(ceil(inCols / bw), ceil(inRows / bw));
    gaussian<<<dimGrid, dimBlock, bwHalo * bwHalo * sizeof(double)>>> (dIn, dOut, kDim, inCols, outCols, outRows);
    errCatch(cudaDeviceSynchronize());
    errCatch(cudaMemcpy(hOut.data(), dOut, vBytes(hOut), cudaMemcpyDeviceToHost));

    for (auto& value : hOut)
        max = (value > max) ? value : max;
    for (auto& value : hOut)
        value = (value * 255) / max;

    vector<int> toInt(hOut.begin(), hOut.end());
    output = Mat(toInt).reshape(0, inRows);
    output.convertTo(output, CV_8UC1);
    output = output(Rect(0, 0, outCols, outRows));

    errCatch(cudaFree(dIn));
    errCatch(cudaFree(dOut));
}

int main(int argc, char* argv[]){
    if(argc>2){
        cerr<<"Only Input image is required!\n";
        return 1;
    }else if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <input_image>" << endl;
        return 1;
    }
    //Load image into OpenCV matrix and transfer to vector as linearized matrix
    int kDim = 5;
    Mat image = imread(argv[1], IMREAD_COLOR);
    vector<Mat> rgbChannels(3);
    split(image, rgbChannels);

    Mat blurredChannels[3];
    for (int i = 0; i < 3; ++i)
        blurChannel(rgbChannels[i], blurredChannels[i], kDim);

    Mat output;
    merge(blurredChannels, 3, output);
    imshow("Blurred Color Image", output);
    waitKey(0);
    imwrite("blurred_result.jpg", output);
}