# Cell 1
print("hello world")

# ----------------------------------------------------------------------------

# Cell 2
from google.colab import drive
drive.mount('/content/drive')

# Install Keras 2 compatibility layer for TF 2.16+
# This is needed because Colab ships TF 2.16+ with Keras 3,
# which breaks the standalone `from keras.*` imports and .h5 weight loading.
!pip install tf_keras
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"


# ----------------------------------------------------------------------------

# Cell 3
# Author: Feng Jin. Contact info: fengjin@email.arizona.edu
import argparse, os
import matplotlib.pyplot as plt
import numpy as np
import random as rn
import tensorflow as tf
from keras import backend as K
from keras import optimizers
from keras.layers import Input, Dense, Flatten, Lambda, Concatenate, Reshape, \
    TimeDistributed, LSTM, RepeatVector, SimpleRNN, Activation
from keras.models import Model, load_model
from keras.callbacks import TensorBoard
from keras.losses import mean_squared_error as mse
from keras.utils import plot_model

import matplotlib.pylab as pylab
params = {'legend.fontsize': 'x-large',
        #   'figure.figsize': (19.2, 10.8),
         'axes.labelsize': 'x-large',
         'axes.titlesize':'x-large',
         'xtick.labelsize':'x-large',
         'ytick.labelsize':'x-large'}
pylab.rcParams.update(params)

class data_preproc:
    def __init__(self):
        # One motion pattern is as (self.frames_per_pattern, self.points_per_frame, self.features_per_point)
        self.frames_per_pattern     = 10 # For 1 second for 10 fps radar rate
        self.points_per_frame       = 64 # We want to oversample every radar frame to 64 points while keeping the mean and variance the same
        self.features_per_point     = 4  # The radar can provides us (x, y, z, Doppler, RCS), but we only keep the first four feature, i.e. (x, y, z, Doppler)

        # Train and test data split ratio
        self.split_ratio            = 0.8

        # Rotation matrix due to tilt angle
        tilt_angle  = 10.0 # degrees
        self.height = 1.8   # meters
        self.rotation_matrix = np.array([[1.0, 0.0, 0.0],\
                                        [0.0, np.cos(np.deg2rad(tilt_angle)), np.sin(np.deg2rad(tilt_angle))],\
                                        [0.0, -np.sin(np.deg2rad(tilt_angle)), np.cos(np.deg2rad(tilt_angle))]])

    def load_bin(self, binfile_path, fortrain=True):
        # Record centroid history for analysis purpose
        centroidX_his = []
        centroidY_his = []
        centroidZ_his = []
        centroidVz_his = []

        # Load the recorded bin file
        raw_pointcloud = np.load(binfile_path, allow_pickle=True)

        # Accumulated the motion patterns with (self.frames_per_pattern) frames
        total_pattern = []
        for idx in range(len(raw_pointcloud)-self.frames_per_pattern):
            total_pattern.append(raw_pointcloud[idx : (idx + self.frames_per_pattern)])

        # Original point vector in the .bin file:
        #   [frame number, point ID, target ID, \\ Basic information
        #   centroidX, centroidY, centroidZ, centroidVelocityX, centroidVelocityY, centroidVelocityZ, \\ Centorid information
        #   range, azimuth angle, elevation angle, Doppler, SNR, noise level] \\ Point information
        # Extract the feature vector (delta_x, delta_y, z, D, pointRCS) from the original point vector and do data oversampling proposed in the paper
        total_processed_pattern = []
        total_processed_no_norm = []
        for pattern in total_pattern:
            # Get the centroid information from the very first frame in a pattern and do coordiante transformation
            # As the centroid is already in the radar Cartesian coordinates, we just need to transfer it to the ground Cartesian coordinates
            centroidX, centroidY, centroidZ, centroidVx, centroidVy, centroidVz = pattern[0][0][3], pattern[0][0][4], pattern[0][0][5], pattern[0][0][6], pattern[0][0][7], pattern[0][0][8]
            results      = np.matmul(self.rotation_matrix, np.array([centroidX,centroidY,centroidZ]))
            centroidX    = results[0]
            centroidY    = results[1]
            centroidZ    = results[2] + self.height

            # Rotate velocity vector to ground coordinates (no height offset for velocity)
            vel_results      = np.matmul(self.rotation_matrix, np.array([centroidVx, centroidVy, centroidVz]))
            centroidVz_ground = vel_results[2]

            # Record the centroid history over time
            centroidX_his.append(centroidX)
            centroidY_his.append(centroidY)
            centroidZ_his.append(centroidZ)
            centroidVz_his.append(centroidVz_ground)

            processed_pattern  = []
            for frame in pattern:
                processed_frame = []
                for point in frame:
                    # Get the original point information.
                    pointR, pointAZ, pointEL, pointD, pointSNR, pointNoise = point[9], point[10], point[11], point[12], point[13], point[14]

                    # Get the point's position in the Cartesian coord and then do coordiante transformation
                    pointX      = pointR*np.cos(pointEL)*np.sin(pointAZ)
                    pointY      = pointR*np.cos(pointEL)*np.cos(pointAZ)
                    pointZ      = pointR*np.sin(pointEL)
                    results     = np.matmul(self.rotation_matrix, np.array([pointX, pointY, pointZ]))
                    pointX      = results[0]
                    pointY      = results[1]
                    pointZ      = results[2] + self.height

                    # Subtract the point's position from the centroid in the very first frame in a motion pattern
                    delta_x     = pointX - centroidX
                    delta_y     = pointY - centroidY
                    delta_z     = pointZ
                    delta_D     = pointD
                    pointRCS    = 4*10*np.log10(pointR) + pointSNR*0.1 + pointNoise*0.1 # in dBsm

                    # Form the feature vector for each frame
                    feature_vector = [delta_x, delta_y, delta_z, delta_D, pointRCS]
                    processed_frame.append(feature_vector[0:self.features_per_point]) # Only keep 3D spatial info and the Doppler
                processed_pattern.append(processed_frame)
                # Do the data oversampling proposed in the paper
            processed_pattern_oversampled = self.proposed_oversampling(processed_pattern) # UPDATE - change this line to be done once per frame, not on every frame
            total_processed_pattern.append(processed_pattern_oversampled)

        total_processed_pattern_np = np.array(total_processed_pattern)

        # Train and test split
        split_idx   = int(total_processed_pattern_np.shape[0]*self.split_ratio)
        traindata   = total_processed_pattern_np[0:split_idx]
        testdata    = total_processed_pattern_np[split_idx:]

        if fortrain is True: # For training, need data split to obtain both training and testing dataset
            print("INFO: Total normal motion pattern data shape: " + str(total_processed_pattern_np.shape))
            print("INFO: Training motion pattern data shape" + str(traindata.shape))
            print("INFO: Testing motion pattern data shape" + str(testdata.shape))
            return traindata, testdata
        else: # For inference on anomaly dataset
            print("INFO: Total inference motion pattern data shape: " + str(total_processed_pattern_np.shape))
            return total_processed_pattern, centroidZ_his, centroidVz_his

    def proposed_oversampling(self, processed_pointcloud):
        # # Check the input
        # point_list = []
        # for frame in processed_pointcloud:
        #     point_list.extend(frame)
        # point_list_np  = np.array(point_list)
        # assert (point_list_np.shape[-1] == self.features_per_point), ("ERROR: Input processed_pointcloud has different feature length rather than %s!" %(self.features_per_point))

        # Do the data oversampling
        processed_pointcloud_oversampled = []
        for frame in processed_pointcloud:
            frame_np = np.array(frame)
            # Check if it's empty frame
            N = self.points_per_frame
            M = frame_np.shape[0]
            assert (M != 0), "ERROR: empty frame detected!"
            # Rescale and padding
            mean        = np.mean(frame_np, axis=0)
            sigma       = np.std(frame_np, axis=0)
            frame_np    = np.sqrt(N/M)*frame_np + mean - np.sqrt(N/M)*mean # Rescale
            frame_oversampled = frame_np.tolist()
            frame_oversampled.extend([mean]*(N-M)) # Padding with mean
            # # Check if mean and sigma keeps the same. Comment for saving time.
            # new_mean    = np.mean(np.array(frame_oversampled), axis=0)
            # new_sigma   = np.std(np.array(frame_oversampled), axis=0)
            # assert np.sum(np.abs(new_mean-mean))<1e-5, ("ERROR: Mean rescale and padding error!")
            # assert np.sum(np.abs(new_sigma-sigma))<1e-5, ("ERROR: Sigma rescale and padding error!")
            processed_pointcloud_oversampled.append(frame_oversampled)

        processed_pointcloud_oversampled_np = np.array(processed_pointcloud_oversampled)
        assert (processed_pointcloud_oversampled_np.shape[-2] == self.points_per_frame), ("ERROR: The new_frame_data has different number of points per frame rather than %s!" %(self.points_per_frame))
        assert (processed_pointcloud_oversampled_np.shape[-1] == self.features_per_point), ("ERROR: The new_frame_data has different feature length rather than %s!" %(self.features_per_point))

        return processed_pointcloud_oversampled_np

class autoencoder_mdl:
    def __init__(self, model_dir):
        self.model_dir = model_dir

    # --- NEW: Shared Helper Function to Build Model Structure ---
    def _build_HVRAE_architecture(self):
        # Model Parameters
        n_frames       = 10
        n_points       = 64
        n_features     = 4
        n_intermidiate = 64
        n_latentdim    = 16

        # Define input
        inputs          = Input(shape=(n_frames, n_points, n_features))
        input_flatten   = TimeDistributed(Flatten(data_format='channels_last'))(inputs)

        # VAE Encoder: q(z|X)
        input_flatten   = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(input_flatten)
        Z_mean          = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_mean')(input_flatten)
        Z_log_var       = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_log_var')(input_flatten)

        # Sampling Function (The "Lambda" logic)
        def sampling(args):
            Z_mean, Z_log_var   = args

            # 1. Get the full shape as a tensor (works for dynamic & static dims)
            shape               = tf.shape(Z_mean)
            batch_size          = shape[0]
            n_frames            = shape[1]
            n_latentdim         = shape[2]

            # 2. Generate noise using standard TF
            epsilon             = tf.random.normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0)

            # 3. Apply the reparameterization trick
            return Z_mean + tf.exp(0.5 * Z_log_var) * epsilon

        # Lambda Layer
        Z = Lambda(sampling, output_shape=(n_frames, n_latentdim))([Z_mean, Z_log_var])

        # RNN Autoencoder
        encoder_feature = SimpleRNN(n_latentdim, activation='tanh', return_sequences=False)(Z)
        decoder_feature = RepeatVector(n_frames)(encoder_feature)
        decoder_feature = SimpleRNN(n_latentdim, activation='tanh', return_sequences=True)(decoder_feature)
        decoder_feature = Lambda(lambda x: tf.reverse(x, axis=[-2]))(decoder_feature)

        # VAE Decoder: p(X|z)
        X_latent        = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(decoder_feature)
        pXz_mean        = TimeDistributed(Dense(n_features, activation=None))(X_latent)
        pXz_logvar      = TimeDistributed(Dense(n_features, activation=None))(X_latent)

        # Reshape Output
        pXz     = Concatenate()([pXz_mean, pXz_logvar])
        pXz     = TimeDistributed(RepeatVector(n_points))(pXz)
        outputs = TimeDistributed(Reshape((n_points, n_features*2)))(pXz)

        # Return the uncompiled model
        return Model(inputs, outputs), Z_log_var, Z_mean

    # # Variational Recurrent Autoencoder (HVRAE)
    # def HVRAE_train(self, train_data, test_data):
    #     # In one motion pattern we have
    #     n_frames       = 10
    #     n_points       = 64
    #     n_features     = 4

    #     # Dimension is going down for encoding. Decoding is just a reflection of encoding.
    #     n_intermidiate    = 64
    #     n_latentdim       = 16

    #     # Define input
    #     inputs                  = Input(shape=(n_frames, n_points, n_features))
    #     input_flatten           = TimeDistributed(Flatten(None))(inputs)

    #     # VAE: q(z|X). Input: motion pattern. Output: mean and log(sigma^2) for q(z|X).
    #     input_flatten           = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(input_flatten)
    #     Z_mean                  = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_mean')(input_flatten)
    #     Z_log_var               = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_log_var')(input_flatten)
    #     def sampling(args): # Instead of sampling from Q(z|X), sample epsilon = N(0,I), z = z_mean + sqrt(var) * epsilon
    #         Z_mean, Z_log_var   = args
    #         batch_size          = K.shape(Z_mean)[0]
    #         n_frames            = K.int_shape(Z_mean)[1]
    #         n_latentdim         = K.int_shape(Z_mean)[2]
    #         # For reproducibility, we set the seed=37
    #         epsilon             = K.random_normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0, seed=None)
    #         Z                   = Z_mean + K.exp(0.5*Z_log_var) * epsilon # The reparameterization trick
    #         return  Z
    #     # VAE: sampling z ~ q(z|X) using reparameterization trick. Output: samples of z.
    #     Z                       = Lambda(sampling)([Z_mean, Z_log_var])

    #     # RNN Autoencoder. Output: reconstructed z.
    #     encoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=False)(Z)
    #     decoder_feature         = RepeatVector(n_frames)(encoder_feature)
    #     decoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=True)(decoder_feature)
    #     decoder_feature         = Lambda(lambda x: tf.reverse(x, axis=[-2]))(decoder_feature)

    #     # VAE: p(X|z). Output: mean and log(sigma^2) for p(X|z).
    #     X_latent                = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(decoder_feature)
    #     pXz_mean                = TimeDistributed(Dense(n_features, activation=None))(X_latent)
    #     pXz_logvar              = TimeDistributed(Dense(n_features, activation=None))(X_latent)

    #     # Reshape the output. Output: (n_frames, n_points, n_features*2).
    #     # In each frame, every point has a corresponding mean vector with length of n_features and a log(sigma^2) vector with length of n_features.
    #     pXz                     = Concatenate()([pXz_mean, pXz_logvar])
    #     pXz                     = TimeDistributed(RepeatVector(n_points))(pXz)
    #     outputs                 = TimeDistributed(Reshape((n_points, n_features*2)))(pXz)

    #     # Build the model
    #     self.HVRAE_mdl = Model(inputs, outputs)
    #     print(self.HHVRAE_mdl.summary())
    def HVRAE_train(self, train_data, test_data):
        # Build the model architecture
        self.HVRAE_mdl, Z_log_var, Z_mean = self._build_HVRAE_architecture()
        print(self.HVRAE_mdl.summary())

        # Calculate HVRAE loss proposed in the paper
        def HVRAE_loss(y_true, y_pred):
            batch_size      = K.shape(y_true)[0]
            n_frames        = K.shape(y_true)[1]
            n_features      = K.shape(y_true)[-1]

            mean            = y_pred[:, :, :, :n_features]
            logvar          = y_pred[:, :, :, n_features:]
            var             = K.exp(logvar)

            y_true_reshape  = K.reshape(y_true, (batch_size, n_frames, -1))
            mean            = K.reshape(mean, (batch_size, n_frames, -1))
            var             = K.reshape(var, (batch_size, n_frames, -1))
            logvar          = K.reshape(logvar, (batch_size, n_frames, -1))

            # E[log_pXz] ~= log_pXz
            log_pXz         = K.square(y_true_reshape - mean)/var
            log_pXz         = K.sum(0.5*log_pXz, axis=-1)

            # KL divergence between q(z|x) and p(z)
            kl_loss         = -0.5 * K.sum(1 + Z_log_var - K.square(Z_mean) - K.exp(Z_log_var), axis=-1)

            # HVRAE loss is log_pXz + kl_loss
            HVRAE_loss        = K.mean(log_pXz + kl_loss) # Do mean over batches
            return HVRAE_loss

        # Define stochastic gradient descent optimizer Adam
        adam    = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
        # Compile the model
        self.HVRAE_mdl.compile(optimizer=adam, loss=HVRAE_loss)

        # Train the model
        self.HVRAE_mdl.fit(train_data, train_data, # Train on the normal training dataset in an unsupervised way
                epochs=5,
                batch_size=8,
                shuffle=False,
                validation_data=(test_data, test_data), # Testing on the normal tesing dataset
                callbacks=[TensorBoard(log_dir=(self.model_dir + "/../model_history/HVRAE_online"))])
        self.HVRAE_mdl.save(self.model_dir + 'HVRAE_mdl_online.h5')
        # plot_model(self.HVRAE_mdl, show_shapes =True, to_file=self.model_dir+'HVRAE_mdl_online.png')
        print("INFO: Training is done!")
        print("*********************************************************************")

    def HVRAE_predict(self, inferencedata):
        inferencedata = np.array(inferencedata)
        K.clear_session()

        def sampling_predict(args): # Instead of sampling from Q(z|X), sample epsilon = N(0,I), z = z_mean + sqrt(var) * epsilon
            Z_mean, Z_log_var   = args

            # 1. Get the full shape as a tensor (works for dynamic & static dims)
            shape               = tf.shape(Z_mean)
            batch_size          = shape[0]
            n_frames            = shape[1]
            n_latentdim         = shape[2]

            # 2. Generate noise using standard TF
            epsilon             = tf.random.normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0)

            # 3. Apply the reparameterization trick
            return Z_mean + tf.exp(0.5 * Z_log_var) * epsilon


        # Load saved model
        # model = load_model(self.model_dir + 'HVRAE_mdl.h5', compile = False, safe_mode=False, custom_objects={
        #                                                         'sampling': sampling_predict,
        #                                                         'tf': tf,
        #                                                         'Flatten': Flatten,
        #                                                         'Dense': Dense})
        # 1. Build the empty structure using your local code
        # (This sets up all the custom objects, layers, and lambdas automatically)
        model = self._build_HVRAE_architecture()[0]

        # 2. Fill it with the trained numbers
        model.load_weights(self.model_dir + 'HVRAE_mdl.h5')

        adam  = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
        # Because we do not train the model, the loss function does not matter here.
        # Adding MSE as loss is omly for compiling the model. We can add any loss function here.
        # This is because our HVRAE loss function is customized function, we can not simply add it here.
        # We will define and call the HVRAE loss later.
        model.compile(optimizer=adam, loss=mse)
        print("INFO: Model loaded from " + self.model_dir + 'HVRAE_mdl.h5')

        get_z_mean_model    = Model(inputs=model.input, outputs=model.get_layer('qzx_mean').output)
        get_z_log_var_model = Model(inputs=model.input, outputs=model.get_layer('qzx_log_var').output)

        # Numpy version of HVRAE_loss function
        def HVRAE_loss(y_true, y_pred, Z_mean, Z_log_var):
            batch_size      = y_true.shape[0]
            n_frames        = y_true.shape[1]
            n_features      = y_true.shape[-1]

            mean            = y_pred[:, :, :, :n_features]
            logvar          = y_pred[:, :, :, n_features:]
            var             = np.exp(logvar)

            y_true_reshape  = np.reshape(y_true, (batch_size, n_frames, -1))
            mean            = np.reshape(mean, (batch_size, n_frames, -1))
            var             = np.reshape(var, (batch_size, n_frames, -1))
            logvar          = np.reshape(logvar, (batch_size, n_frames, -1))

            # E[log_pXz] ~= log_pXz
            # log_pXz       = K.square(y_true_reshape-mean)/var + logvar
            log_pXz         = np.square(y_true_reshape - mean)/var
            log_pXz         = np.sum(0.5*log_pXz, axis=-1)

            # KL divergence between q(z|x) and p(z)
            kl_loss         = -0.5 * np.sum(1 + Z_log_var - np.square(Z_mean) - np.exp(Z_log_var), axis=-1)

            # HVRAE loss is log_pXz + kl_loss
            HVRAE_loss        = np.mean(log_pXz + kl_loss) # Do mean over batches
            return HVRAE_loss

        print("INFO: Start to predict...")
        all_predictions     = model.predict(inferencedata, batch_size=64, verbose=0)
        all_z_mean          = get_z_mean_model.predict(inferencedata, batch_size=64, verbose=0)
        all_z_log_var       = get_z_log_var_model.predict(inferencedata, batch_size=64, verbose=0)

        n_features          = inferencedata.shape[-1]
        mean_pred           = all_predictions[:, :, :, :n_features]
        logvar_pred         = all_predictions[:, :, :, n_features:]
        var_pred            = np.exp(logvar_pred)

        y_reshape           = inferencedata.reshape(inferencedata.shape[0], inferencedata.shape[1], -1)
        mean_reshape        = mean_pred.reshape(mean_pred.shape[0], mean_pred.shape[1], -1)
        var_reshape         = var_pred.reshape(var_pred.shape[0], var_pred.shape[1], -1)

        log_pXz             = np.sum(0.5 * np.square(y_reshape - mean_reshape) / var_reshape, axis=-1)
        kl_loss             = -0.5 * np.sum(1 + all_z_log_var - np.square(all_z_mean) - np.exp(all_z_log_var), axis=-1)
        loss_per_pattern    = np.mean(log_pXz + kl_loss, axis=-1)
        loss_history        = loss_per_pattern.tolist()
        print("INFO: Prediction is done!")

        return loss_history


    def _build_HVRAE_SL_architecture(self):
        n_frames       = 10
        n_points       = 64
        n_features     = 4

        # Dimension is going down for encoding. Decoding is just a reflection of encoding.
        n_intermidiate    = 64
        n_latentdim       = 16

        # Define input
        inputs                  = Input(shape=(n_frames, n_points, n_features))
        input_flatten           = TimeDistributed(Flatten(None))(inputs)

        # VAE: q(z|X). Input: motion pattern. Output: mean and log(sigma^2) for q(z|X).
        input_flatten           = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(input_flatten)
        Z_mean                  = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_mean')(input_flatten)
        Z_log_var               = TimeDistributed(Dense(n_latentdim, activation=None), name='qzx_log_var')(input_flatten)
        def sampling(args): # Instead of sampling from Q(z|X), sample epsilon = N(0,I), z = z_mean + sqrt(var) * epsilon
            Z_mean, Z_log_var   = args

            # 1. Get the full shape as a tensor (works for dynamic & static dims)
            shape               = tf.shape(Z_mean)
            batch_size          = shape[0]
            n_frames            = shape[1]
            n_latentdim         = shape[2]

            # 2. Generate noise using standard TF
            epsilon             = tf.random.normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0)

            # 3. Apply the reparameterization trick
            return Z_mean + tf.exp(0.5 * Z_log_var) * epsilon

        # VAE: sampling z ~ q(z|X) using reparameterization trick. Output: samples of z.
        Z                       = Lambda(sampling)([Z_mean, Z_log_var])

        # RNN Autoencoder. Output: reconstructed z.
        encoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=False)(Z)
        decoder_feature         = RepeatVector(n_frames)(encoder_feature)
        decoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=True)(decoder_feature)
        decoder_feature         = Lambda(lambda x: tf.reverse(x, axis=[-2]))(decoder_feature)

        # VAE: p(X|z). Output: mean for p(X|z).
        X_latent                = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(decoder_feature)
        pXz_mean                = TimeDistributed(Dense(n_points * n_features, activation=None))(X_latent)

        # Reshape the output. Output: (n_frames, n_points, n_features).
        # In each frame, every point has a corresponding mean vector with length of n_features.
        outputs                 = TimeDistributed(Reshape((n_points, n_features)))(pXz_mean)
        return Model(inputs, outputs), Z_log_var, Z_mean

    # Baseline #1: HVRAE_SL with simplified loss function
    def HVRAE_SL_train(self, train_data, test_data):
        # In one motion pattern we have

        # Build the model
        self.HVRAE_SL_mdl, Z_log_var, Z_mean = self._build_HVRAE_SL_architecture()
        print(self.HVRAE_SL_mdl.summary())

        # Calculate HVRAE loss proposed in the paper
        def HVRAE_loss(y_true, y_pred):
            batch_size      = K.shape(y_true)[0]
            n_frames        = K.shape(y_true)[1]
            n_features      = K.shape(y_true)[-1]

            mean            = y_pred

            y_true_reshape  = K.reshape(y_true, (batch_size, n_frames, -1))
            mean            = K.reshape(mean, (batch_size, n_frames, -1))

            # E[log_pXz] ~= log_pXz
            # In this case, the loss is MSE
            log_pXz         = K.square(y_true_reshape - mean)
            log_pXz         = K.sum(0.5*log_pXz, axis=-1)
            log_pXz         = mse(y_true_reshape, mean)

            # KL divergence between q(z|x) and p(z)
            kl_loss         = -0.5 * K.sum(1 + Z_log_var - K.square(Z_mean) - K.exp(Z_log_var), axis=-1)

            # HVRAE loss is log_pXz + kl_loss
            HVRAE_loss        = K.mean(log_pXz + kl_loss) # Do mean over batches
            return HVRAE_loss

        # Define stochastic gradient descent optimizer Adam
        adam    = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
        # Compile the model
        self.HVRAE_SL_mdl.compile(optimizer=adam, loss=HVRAE_loss)

        # Train the model
        self.HVRAE_SL_mdl.fit(train_data, train_data, # Train on the normal training dataset in an unsupervised way
                epochs=5,
                batch_size=8,
                shuffle=False,
                validation_data=(test_data, test_data), # Testing on the normal tesing dataset
                callbacks=[TensorBoard(log_dir=(self.model_dir + "/../model_history/HVRAE_SL_online"))])
        self.HVRAE_SL_mdl.save(self.model_dir + 'HVRAE_SL_mdl_online.h5')
        # plot_model(self.HVRAE_SL_mdl, show_shapes =True, to_file=self.model_dir+'HVRAE_SL_mdl_online.png')
        print("INFO: Training is done!")
        print("*********************************************************************")

    def HVRAE_SL_predict(self, inferencedata):
        inferencedata = np.array(inferencedata)
        K.clear_session()

        def sampling_predict(args): # Instead of sampling from Q(z|X), sample epsilon = N(0,I), z = z_mean + sqrt(var) * epsilon
            Z_mean, Z_log_var   = args

            # 1. Get the full shape as a tensor (works for dynamic & static dims)
            shape               = tf.shape(Z_mean)
            batch_size          = shape[0]
            n_frames            = shape[1]
            n_latentdim         = shape[2]

            # 2. Generate noise using standard TF
            epsilon             = tf.random.normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0)

            # 3. Apply the reparameterization trick
            return Z_mean + tf.exp(0.5 * Z_log_var) * epsilon

            # Z_mean, Z_log_var   = args
            # batch_size          = K.shape(Z_mean)[0]
            # n_frames            = K.int_shape(Z_mean)[1]
            # n_latentdim         = K.int_shape(Z_mean)[2]
            # # For reproducibility, we set the seed=37
            # epsilon             = K.random_normal(shape=(batch_size, n_frames, n_latentdim), mean=0., stddev=1.0, seed=None)
            # Z                   = Z_mean + K.exp(0.5*Z_log_var) * epsilon # The reparameterization trick
            # return  Z

        # Load the saved model
        # model = load_model(self.model_dir + 'HVRAE_SL_mdl.h5', compile = False, custom_objects={'sampling': sampling_predict, 'tf': tf})

        # 1. Build the empty structure using your local code
        # (This sets up all the custom objects, layers, and lambdas automatically)
        model = self._build_HVRAE_SL_architecture()[0]

        # 2. Fill it with the trained numbers
        model.load_weights(self.model_dir + 'HVRAE_SL_mdl.h5')
        adam  = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
        # Because we do not train the model, the loss function does not matter here.
        # Adding MSE as loss is omly for compiling the model. We can add any loss function here.
        # This is because our HVRAE loss function is customized function, we can not simply add it here.
        # We will define and call the HVRAE loss later.
        model.compile(optimizer=adam, loss=mse)
        print("INFO: Model loaded from " + self.model_dir + 'HVRAE_SL_mdl.h5')

        get_z_mean_model    = Model(inputs=model.input, outputs=model.get_layer('qzx_mean').output)
        get_z_log_var_model = Model(inputs=model.input, outputs=model.get_layer('qzx_log_var').output)

        # Numpy version of HVRAE_loss function
        def HVRAE_loss(y_true, y_pred, Z_mean, Z_log_var):
            batch_size      = y_true.shape[0]
            n_frames        = y_true.shape[1]
            n_features      = y_true.shape[-1]

            mean            = y_pred

            y_true_reshape  = np.reshape(y_true, (batch_size, n_frames, -1))
            mean            = np.reshape(mean, (batch_size, n_frames, -1))

            # E[log_pXz] ~= log_pXz
            # In this case, the loss is MSE
            # log_pXz         = np.square(y_true_reshape - mean)
            # log_pXz         = np.sum(0.5*log_pXz, axis=-1)
            log_pXz         = (np.square(y_true_reshape - mean)).mean(axis=-1)

            # KL divergence between q(z|x) and p(z)
            kl_loss         = -0.5 * np.sum(1 + Z_log_var - np.square(Z_mean) - np.exp(Z_log_var), axis=-1)

            # HVRAE loss is log_pXz + kl_loss
            HVRAE_loss        = np.mean(log_pXz + kl_loss) # Do mean over batches
            return HVRAE_loss

        print("INFO: Start to predict...")
        all_predictions     = model.predict(inferencedata, batch_size=64, verbose=0)
        all_z_mean          = get_z_mean_model.predict(inferencedata, batch_size=64, verbose=0)
        all_z_log_var       = get_z_log_var_model.predict(inferencedata, batch_size=64, verbose=0)

        y_reshape           = inferencedata.reshape(inferencedata.shape[0], inferencedata.shape[1], -1)
        mean_reshape        = all_predictions.reshape(all_predictions.shape[0], all_predictions.shape[1], -1)

        log_pXz             = np.mean(np.square(y_reshape - mean_reshape), axis=-1)
        kl_loss             = -0.5 * np.sum(1 + all_z_log_var - np.square(all_z_mean) - np.exp(all_z_log_var), axis=-1)
        loss_per_pattern    = np.mean(log_pXz + kl_loss, axis=-1)
        loss_history        = loss_per_pattern.tolist()
        print("INFO: Prediction is done!")

        return loss_history


    def _build_RAE_architecture(self):
        # In one motion pattern we have
        n_frames       = 10
        n_points       = 64
        n_features     = 4

        # Dimension is going down for encoding. Decoding is just a reflection of encoding.
        n_intermidiate    = 64
        n_latentdim       = 16

        # Define input
        inputs                  = Input(shape=(n_frames, n_points, n_features))
        input_flatten           = TimeDistributed(Flatten(None))(inputs)

        # Embedding or feature compression
        encoder_feature         = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(input_flatten)
        encoder_feature         = TimeDistributed(Dense(n_latentdim, activation='tanh'))(encoder_feature)

        # RNN Autoencoder.
        encoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=False)(encoder_feature)
        decoder_feature         = RepeatVector(n_frames)(encoder_feature)
        decoder_feature         = SimpleRNN(n_latentdim, activation='tanh', return_sequences=True)(decoder_feature)
        decoder_feature         = Lambda(lambda x: tf.reverse(x, axis=[-2]))(decoder_feature)

        # Embedding or feature compression
        decoder_feature         = TimeDistributed(Dense(n_intermidiate, activation='tanh'))(decoder_feature)
        decoder_feature         = TimeDistributed(Dense(n_points*n_features, activation='tanh'))(decoder_feature)

        # Reshape
        outputs                 = TimeDistributed(Reshape((n_points, n_features)))(decoder_feature)
        return Model(inputs, outputs)

    # Baseline #2: Recurrent AE
    def RAE_train(self, train_data, test_data):


        # Build the model
        self.RAE_mdl = self._build_RAE_architecture()
        print(self.RAE_mdl.summary())

        # Define stochastic gradient descent optimizer Adam
        adam    = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
        # Compile the model
        self.RAE_mdl.compile(optimizer=adam, loss=mse)

        # Train the model
        self.RAE_mdl.fit(train_data, train_data, # Train on the normal training dataset in an unsupervised way
                epochs=5,
                batch_size=8,
                shuffle=False,
                validation_data=(test_data, test_data), # Testing on the normal tesing dataset
                callbacks=[TensorBoard(log_dir=(self.model_dir + "/../model_history/RAE_online"))])
        self.RAE_mdl.save(self.model_dir + 'RAE_mdl_online.h5')
        # plot_model(self.RAE_mdl, show_shapes =True, to_file=self.model_dir+'RAE_mdl_online.png')
        print("INFO: Training is done!")
        print("*********************************************************************")

    def RAE_predict(self, inferencedata):
        inferencedata = np.array(inferencedata)
        K.clear_session()

        # Load the saved model
        # model = load_model(self.model_dir + 'RAE_mdl.h5', compile = True, custom_objects={'tf': tf})
        model = self._build_RAE_architecture()

        # 2. Fill it with the trained numbers
        model.load_weights(self.model_dir + 'RAE_mdl.h5')
        model.compile(loss=mse)

        # plot_model(model, show_shapes =True, to_file=self.model_dir+'RAE_model.png')
        print("INFO: Start to predict...")
        all_predictions     = model.predict(inferencedata, batch_size=64, verbose=0)
        mse_per_point       = np.mean(np.square(inferencedata - all_predictions), axis=-1)
        mse_per_pattern     = np.mean(mse_per_point, axis=(1, 2))
        loss_history        = mse_per_pattern.tolist()
        print("INFO: Prediction is done!")

        return loss_history




def numerical_velocity(centroidZ_history, frame_duration=0.1):
    """Compute centroidZ velocity via finite differences."""
    vz = [0.0]
    for i in range(1, len(centroidZ_history)):
        vz.append((centroidZ_history[i] - centroidZ_history[i - 1]) / frame_duration)
    return vz



def quadratic_acceleration(centroidZ_history, win=5):
    """Causal vertical acceleration (m/s^2) via a backward local quadratic fit.

    At each index i, fit Z(tau) = a + b*tau + c*tau^2 (tau in frames) by least
    squares over the backward window [i-win+1, i], then Az = 2c, converted to
    m/s^2 with dt = 0.1 s/frame (Az = 2c / dt**2). Backward-looking (causal).
    Indices with fewer than 3 prior samples are set to 0.0. Returns a list
    aligned to centroidZ_history.
    """
    dt = 0.1
    z = np.asarray(centroidZ_history, dtype=float)
    n = len(z)
    az = [0.0] * n
    for i in range(n):
        lo = max(0, i - win + 1)
        seg = z[lo:i + 1]
        m = len(seg)
        if m < 3:
            continue  # need >= 3 points to fit a quadratic
        tau = np.arange(m, dtype=float)
        c = np.polyfit(tau, seg, 2)[0]  # highest-degree coeff first: [c, b, a]
        az[i] = 2.0 * c / (dt ** 2)
    return az

# ----------------------------------------------------------------------------

# Cell 4
class compute_metric:
    def __init__(self):
        pass

    def detect_falls(self, loss_history, centroidZ_history, threshold):
        assert len(loss_history) == len(centroidZ_history), "ERROR: The length of loss history is different than the length of centroidZ history!"
        seq_len                 = len(loss_history)
        win_len                 = 20 # Detection window length on account of 2 seconds for 10 fps radar rate
        centroidZ_dropthres     = 0.6
        i                       = int(win_len/2)
        detected_falls_idx      = []
        # Firstly, detect the fall centers based on the centroidZ drop
        while i < (seq_len - win_len/2):
            detection_window_middle  = i
            detection_window_lf_edge = int(detection_window_middle - win_len/2)
            detection_window_rh_edge = int(detection_window_middle + win_len/2)
            # Search the centroidZ drop
            if centroidZ_history[detection_window_lf_edge] - centroidZ_history[detection_window_rh_edge] >= centroidZ_dropthres:
                detected_falls_idx.append(int(detection_window_middle))
            i += 1

        # Secondly, if a sequence of fall happen within a window less than win_len, we combine these falls into one fall centered at the middle of this sequence
        i = 0
        processed_detected_falls_idx = []
        while i < len(detected_falls_idx):
            j = i
            while True:
                if j == len(detected_falls_idx):
                    break
                if detected_falls_idx[j] - detected_falls_idx[i] > win_len:
                    break
                j += 1
            processed_detected_falls_idx.append(int((detected_falls_idx[i] + detected_falls_idx[j-1])/2))
            i = j

        # Thirdly, find id there is an anomaly level (or loss history) spike in the detection window
        ones_idx                    = np.argwhere(np.array(loss_history)>=threshold).flatten()
        fall_binseq                 = np.zeros(seq_len)
        fall_binseq[ones_idx]       = 1
        final_detected_falls_idx    = []
        i = 0
        while i < len(processed_detected_falls_idx):
            detection_window_middle  = int(processed_detected_falls_idx[i])
            detection_window_lf_edge = int(detection_window_middle - win_len/2)
            detection_window_rh_edge = int(detection_window_middle + win_len/2)
            if 1 in fall_binseq[detection_window_lf_edge:detection_window_rh_edge]:
                final_detected_falls_idx.append(processed_detected_falls_idx[i])
            i += 1

        return final_detected_falls_idx, len(processed_detected_falls_idx)

    def find_tpfpfn(self, detected_falls_idx, gt_falls_idx):
        n_detected_falls    = len(detected_falls_idx)
        falls_tp            = []
        falls_fp            = []
        falls_fn            = list(gt_falls_idx)
        win_len             = 20
        for i in range(n_detected_falls):
            n_gt_falls      = len(falls_fn)
            j               = 0
            while j < n_gt_falls:
                # Find a gt fall index whose window covers the detected fall index, so it's true positive
                if int(falls_fn[j]-win_len/2) <= detected_falls_idx[i] <= int(falls_fn[j]+win_len/2):
                    # Remove the true positive from the gt_falls_idx list, finally only false negative remains
                    falls_fn.pop(j)
                    falls_tp.append(i)
                    break
                j += 1
            # Dn not find a gt fall index whose window covers the detected fall index, so it's false positive
            if j == n_gt_falls:
                falls_fp.append(i)

        return falls_tp, falls_fp, falls_fn

    def cal_roc(self, loss_history, centroidZ_history, gt_falls_idx):
        n_gt_falls = len(gt_falls_idx)
        tpr, fpr = [], []
        for threshold in np.arange(0.0, 10.0, 0.1):
            detected_falls_idx, _           = self.detect_falls(loss_history, centroidZ_history, threshold)
            falls_tp, falls_fp, falls_fn    = self.find_tpfpfn(detected_falls_idx, gt_falls_idx)
            # Save the true positve rate for this threshold.
            if threshold == 0.6:
                print(f"---- regular calculator ----")
                print(f"\tfalls_tp: {falls_tp}")
                print(f"\tfalls_fp: {falls_fp}")
                print(f"\tfalls_fn: {falls_fn}")
                print("-----------------------------")
            tpr.append(len(falls_tp)/n_gt_falls)
            # Save the number of false positve, or missed fall detection, for this threshold
            fpr.append(len(falls_fp))
        return tpr, fpr


class compute_metric_early_predict:
    def __init__(self, prediction_gap, lower_bound=5):
        self.prediction_gap = prediction_gap
        self.lower_bound = lower_bound

    def detect_falls(self, loss_history, centroidZ_history, threshold, centroidZ_thr=0.6, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, weighted=False, weight_scale=1.0, weight_power=1.0, accel_thr=None, g_clamp=9.8):
        assert len(loss_history) == len(centroidZ_history), "ERROR: The length of loss history is different than the length of centroidZ history!"
        seq_len                 = len(loss_history)
        win_len                 = 10
        centroidZ_dropthres     = centroidZ_thr
        i                       = win_len - 1
        detected_falls_idx      = []
        while i < seq_len:
            start_win = i - (win_len - 1)
            end_win = i
            if method == 'drop':
                if centroidZ_history[start_win] - centroidZ_history[end_win] >= centroidZ_dropthres:
                    detected_falls_idx.append(int(end_win))
            elif method == 'velocity':
                assert centroidVz_history is not None, "centroidVz_history required for method='velocity'"
                estimated_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * self.prediction_gap * frame_duration
                if centroidZ_history[start_win] - estimated_Z >= centroidZ_dropthres:
                    detected_falls_idx.append((int(end_win), int(start_win)))
            elif method == 'accel':
                assert centroidVz_history is not None, "centroidVz_history required for method='accel'"
                assert centroidAz_history is not None, "centroidAz_history required for method='accel'"
                # #1: second-order (constant-acceleration) extrapolation of centroidZ.
                # Az is clamped to +/- free-fall; positive (decelerating) Az raises estimated_Z
                # and so suppresses false falls from fast-but-controlled descents.
                t = self.prediction_gap * frame_duration
                az_used = min(max(centroidAz_history[end_win], -g_clamp), g_clamp)
                estimated_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * t + 0.5 * az_used * t ** 2
                drop_ok = centroidZ_history[start_win] - estimated_Z >= centroidZ_dropthres
                # #2: acceleration gate over the recent window near the decision frame
                if accel_thr:
                    gate_lo = max(0, end_win - self.lower_bound)
                    gate_ok = min(centroidAz_history[gate_lo:end_win + 1]) <= -accel_thr
                else:
                    gate_ok = True
                if drop_ok and gate_ok:
                    detected_falls_idx.append((int(end_win), int(start_win)))
            i += 1


        # Anomaly filtering: check if anomaly score exceeds threshold in detection window
        final_detected_falls_idx    = []
        for det_item in detected_falls_idx:
            # Unpack: velocity method stores (end_win, start_win) tuples, drop stores ints
            if isinstance(det_item, tuple):
                det, det_start_win = det_item
            else:
                det, det_start_win = det_item, None

            detection_window_early_buffer = self.lower_bound
            detection_window_start = max(0, det - (win_len - 1) - detection_window_early_buffer)
            detection_window_end = det - (win_len - 1)

            if weighted and method in ('velocity', 'accel') and det_start_win is not None:
                # Weighted anomaly check: lower effective threshold for larger drops
                Z_ref = centroidZ_history[det_start_win]
                passed = False
                for j in range(detection_window_start, detection_window_end + 1):
                    if Z_ref > 0:
                        estimated_Z_j = centroidZ_history[j] + centroidVz_history[j] * self.prediction_gap * frame_duration
                        ratio = max(0, (Z_ref - estimated_Z_j) / Z_ref)
                        weight = 1 + weight_scale * (ratio ** weight_power)
                        effective_threshold = threshold / weight
                    else:
                        effective_threshold = threshold
                    if loss_history[j] >= effective_threshold:
                        passed = True
                        break
                if passed:
                    final_detected_falls_idx.append(det)
            else:
                # Original binary check
                ones_idx_window = [j for j in range(detection_window_start, detection_window_end + 1)
                                   if loss_history[j] >= threshold]
                if ones_idx_window:
                    final_detected_falls_idx.append(det)

        # Count of centroidZ-based candidates (before anomaly filtering)
        return final_detected_falls_idx, len(detected_falls_idx)

    def find_tpfpfn(self, detected_falls_idx, gt_start_falls, gt_predict_frames=None):
        cluster_win_len = 20
        # Step 1: Cluster raw detections (store actual detection values per cluster)
        clustered_falls = []
        i = 0
        while i < len(detected_falls_idx):
            j = i
            while True:
                if j == len(detected_falls_idx):
                    break
                if detected_falls_idx[j] - detected_falls_idx[i] > cluster_win_len:
                    break
                j += 1
            clustered_falls.append(detected_falls_idx[i:j])
            i = j

        # Step 2: Match clusters to GT falls using prediction window
        matched_gt_indices = set()
        tp_cluster_indices = set()
        for cluster_idx, cluster_dets in enumerate(clustered_falls):
            for gt_idx, gt_first in enumerate(gt_start_falls):
                if gt_idx in matched_gt_indices:
                    continue
                window_start = int(gt_first - self.lower_bound)
                window_end = int(gt_first - self.prediction_gap)
                if any(window_start <= det <= window_end for det in cluster_dets):
                    tp_cluster_indices.add(cluster_idx)
                    matched_gt_indices.add(gt_idx)
                    break

        # Step 3: FP = non-TP clusters that don't overlap any GT fall region
        falls_fp = []
        for i in range(len(clustered_falls)):
            if i in tp_cluster_indices:
                continue
            if gt_predict_frames is not None:
                # FP only if no frame in this cluster overlaps any GT fall region
                if any(det in gt_predict_frames for det in clustered_falls[i]):
                    continue
            falls_fp.append(i)
        falls_tp = list(matched_gt_indices)

        falls_fn = [gt_start_falls[i] for i in range(len(gt_start_falls)) if i not in matched_gt_indices]

        # Sanity check: every GT fall is either TP or FN
        assert len(falls_tp) + len(falls_fn) == len(gt_start_falls), \
            f"TP + FN != GT falls: {len(falls_tp)} + {len(falls_fn)} != {len(gt_start_falls)}"

        return falls_tp, falls_fp, falls_fn

    def cal_roc_anomaly(self, loss_history, centroidZ_history, gt_start_falls, gt_predict_frames=None, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, centroidZ_thr=0.6, weighted=False, weight_scale=1.0, weight_power=1.0, accel_thr=None, g_clamp=9.8):
        n_gt_falls = len(gt_start_falls)
        tpr, fpr = [], []
        for threshold in np.arange(0.0, 10.0, 0.1):
            detected_falls_idx, _ = self.detect_falls(loss_history, centroidZ_history, threshold, centroidZ_thr, method=method, centroidVz_history=centroidVz_history, centroidAz_history=centroidAz_history, frame_duration=frame_duration, weighted=weighted, weight_scale=weight_scale, weight_power=weight_power, accel_thr=accel_thr, g_clamp=g_clamp)
            falls_tp, falls_fp, falls_fn = self.find_tpfpfn(detected_falls_idx, gt_start_falls, gt_predict_frames)
            tpr.append(len(falls_tp) / n_gt_falls)
            fpr.append(len(falls_fp))
        return tpr, fpr

    def cal_roc_centroid(self, loss_history, centroidZ_history, gt_start_falls, gt_predict_frames=None, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, anomaly_thr=5, weighted=False, weight_scale=1.0, weight_power=1.0, accel_thr=None, g_clamp=9.8):
        n_gt_falls = len(gt_start_falls)
        tpr, fpr = [], []
        for centroid_thr in np.arange(0.0, 1.5, 0.02):
            detected_falls_idx, _ = self.detect_falls(loss_history, centroidZ_history, anomaly_thr, centroid_thr, method=method, centroidVz_history=centroidVz_history, centroidAz_history=centroidAz_history, frame_duration=frame_duration, weighted=weighted, weight_scale=weight_scale, weight_power=weight_power, accel_thr=accel_thr, g_clamp=g_clamp)

            falls_tp, falls_fp, falls_fn = self.find_tpfpfn(detected_falls_idx, gt_start_falls, gt_predict_frames)
            tpr.append(len(falls_tp) / n_gt_falls)
            fpr.append(len(falls_fp))

        return tpr, fpr

# ----------------------------------------------------------------------------

# Cell 5
# project_path = '/Users/idoyanay/projects/personal_projects/mmpredict/'
project_path = '/content/drive/MyDrive/mmpredict/'

def plot_fall_window(gt_frame, centroidZ_history, loss_histories,
                     plot_margin=30, win_len=10, title=None,
                     gt_label="fall_frame", threshold_line=None,
                     mark_detections=None, labeled_detections=None,
                     centroidZ_thr_line=None,
                     subtitle=None,
                     save_path=None,
                     centroidVz_histories=None,
                     right_axis="anomaly",
                     predicted_point=None,
                     ylim_left=None,
                     ylim_right=None):
    """
    Dual-axis plot: centroidZ (left y) + secondary signal (right y) around gt_frame.

    Args:
        gt_frame: center frame index
        centroidZ_history: list/array of centroid heights
        loss_histories: dict of {name: (loss_array, color)}
        plot_margin: frames before/after gt_frame to show
        win_len: anomaly window length for alignment (default 10)
        title: plot title
        gt_label: label for the GT vertical line
        threshold_line: number or list of (value, color, label) tuples for horizontal lines on anomaly axis
        mark_detections: list of frame indices to mark with vertical lines
        labeled_detections: list of (frame, color, label) tuples for labeled vertical lines
        centroidZ_thr_line: if set, draw horizontal line on centroidZ axis
        centroidVz_histories: dict of {name: (vz_array, color)}, per-frame (no alignment)
        right_axis: "anomaly" (default) or "velocity" — which signal goes on right y-axis
        predicted_point: tuple (frame, z_value, label) to plot a marker on centroidZ axis
        ylim_left: tuple (ymin, ymax) for left y-axis, or None for auto-scale
        ylim_right: tuple (ymin, ymax) for right y-axis, or None for auto-scale
    """
    gt_frame = int(gt_frame)
    plot_lo = max(0, gt_frame - plot_margin)
    plot_hi = min(len(centroidZ_history), gt_frame + plot_margin + 1)
    frames = np.arange(plot_lo, plot_hi)

    # Aligned anomaly: loss_history[j] covers frames [j, j+win_len-1],
    # so the anomaly "ending" at frame i is loss_history[i - (win_len-1)].
    first_loss = list(loss_histories.values())[0][0]
    anom_lo = max(0, plot_lo - (win_len - 1))
    anom_hi = min(len(first_loss), plot_hi - (win_len - 1))
    anom_frames = np.arange(anom_lo + (win_len - 1), anom_hi + (win_len - 1))

    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Centroid Z (m)", color="k")
    ax1.plot(frames, centroidZ_history[plot_lo:plot_hi], "k-", linewidth=2, label="centroidZ")
    ax1.tick_params(axis="y", labelcolor="k")

    if predicted_point is not None:
        pf, pz, plabel = predicted_point
        ax1.scatter([pf], [pz], marker='*', s=150, color='purple', zorder=5, label=plabel)

    ax2 = ax1.twinx()

    if right_axis == "velocity":
        # Right axis: centroidVz traces (per-frame, no alignment needed)
        ax2.set_ylabel("CentroidVz (m/s)", color="gray")
        if centroidVz_histories:
            for name, (vz_arr, color) in centroidVz_histories.items():
                ax2.plot(frames, vz_arr[plot_lo:plot_hi], color + "-", linewidth=1.5, label=name)
        # Left axis also gets anomaly traces (aligned)
        for name, (loss_arr, color) in loss_histories.items():
            ax1.plot(anom_frames, loss_arr[anom_lo:anom_hi], color + "-", linewidth=1.5, label=name)
    else:
        # Right axis: anomaly scores (aligned)
        ax2.set_ylabel("Anomaly Score", color="gray")
        for name, (loss_arr, color) in loss_histories.items():
            ax2.plot(anom_frames, loss_arr[anom_lo:anom_hi], color + "-", linewidth=1.5, label=name)
        # Left axis also gets centroidVz traces (per-frame)
        if centroidVz_histories:
            for name, (vz_arr, color) in centroidVz_histories.items():
                ax1.plot(frames, vz_arr[plot_lo:plot_hi], color + "-", linewidth=1.5, label=name)
    ax2.tick_params(axis="y", labelcolor="gray")
    if ylim_left is not None:
        ax1.set_ylim(ylim_left)
    if ylim_right is not None:
        ax2.set_ylim(ylim_right)

    if threshold_line is not None:
        thr_ax = ax2 if right_axis == "anomaly" else ax1
        if isinstance(threshold_line, (int, float)):
            thr_ax.axhline(y=threshold_line, color="gray", linestyle="--", alpha=0.5, label=f"threshold={threshold_line}")
        else:
            for thr_val, thr_color, thr_label in threshold_line:
                thr_ax.axhline(y=thr_val, color=thr_color, linestyle="--", alpha=0.5, label=thr_label)

    ax1.axvline(x=gt_frame, color="orange", linestyle="--", linewidth=2, label=f"{gt_label}={gt_frame}")

    if mark_detections:
        for det_frame in mark_detections:
            ax1.axvline(x=det_frame, color="red", linestyle=":", linewidth=1, alpha=0.7)

    if labeled_detections:
        for det_frame, det_color, det_label in labeled_detections:
            ax1.axvline(x=det_frame, color=det_color, linestyle="--", linewidth=1.5, alpha=0.8, label=det_label)

    if centroidZ_thr_line is not None:
        ax1.axhline(y=centroidZ_thr_line, color="blue", linestyle=":", alpha=0.4, label=f"centroidZ_thr={centroidZ_thr_line}")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize="small")
    if title and subtitle:
        fig.suptitle(title, fontsize=13)
        ax1.set_title(subtitle, fontsize=10, color='gray')
    elif title:
        plt.title(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()

def cluster_detections(detected_falls_idx, cluster_win_len=20):
    clustered = []
    i = 0
    while i < len(detected_falls_idx):
        j = i
        while j < len(detected_falls_idx) and detected_falls_idx[j] - detected_falls_idx[i] <= cluster_win_len:
            j += 1
        clustered.append(detected_falls_idx[i:j])
        i = j
    return clustered

def cluster_overlaps(cluster, other_clusters, margin=20):
    c_min, c_max = min(cluster), max(cluster)
    for oc in other_clusters:
        oc_min, oc_max = min(oc), max(oc)
        if c_min <= oc_max + margin and c_max >= oc_min - margin:
            return True
    return False

def local_maxima_top_n(numbers, n=4, window=15):
    candidates = []
    for i, val in enumerate(numbers):
        lo = max(0, i - window)
        hi = min(len(numbers), i + window + 1)
        if val == max(numbers[lo:hi]):
            candidates.append((val, i))
    candidates.sort(reverse=True)
    return candidates[:n]

# ----------------------------------------------------------------------------

# Cell 6
# Load inference dataset and the ground truth timesheet
inferencedata_file_falls                      = project_path + 'data/DS1/DS1_4falls'
inferencedata_falls, centroidZ_history_falls, centroidVz_history_falls = data_preproc().load_bin(inferencedata_file_falls + '.npy', fortrain=False)

inferencedata_file_normal                      = project_path + 'data/DS1/DS1_4normal'
inferencedata_normal, centroidZ_history_normal, centroidVz_history_normal = data_preproc().load_bin(inferencedata_file_normal + '.npy', fortrain=False)

# ---- concatinate the falls and normal data for better initial testing ---- #
inferencedata_falls_normal = inferencedata_falls + inferencedata_normal
centroidZ_history_falls_normal = centroidZ_history_falls + centroidZ_history_normal
centroidVz_history_falls_normal = centroidVz_history_falls + centroidVz_history_normal

# --- calculate the gt_falls_idx (by knowing that there are only 4 falls)
centroidZ_history_np = np.array(centroidZ_history_falls)
n = len(centroidZ_history_np)
window_size = 100

# Find the index of the minimum value in each 100-sample window
window_mins = []
for start in range(0, n, window_size):
    end = min(start + window_size, n)
    window = centroidZ_history_np[start:end]
    local_min_idx = np.argmin(window) + start  # offset by window start
    window_mins.append((centroidZ_history_np[local_min_idx], local_min_idx))

# Sort by value and take the 4 smallest
window_mins.sort(key=lambda x: x[0])
gt_falls_idx = [idx for _, idx in window_mins[:4]]


# Load the models
model                                   = autoencoder_mdl(model_dir = project_path + 'saved_model/')

HVRAE_loss_history_falls                       = model.HVRAE_predict(inferencedata_falls)
HVRAE_loss_history_normal                       = model.HVRAE_predict(inferencedata_normal)

HVRAE_SL_loss_history_falls                    = model.HVRAE_SL_predict(inferencedata_falls)
HVRAE_SL_loss_history_normal                    = model.HVRAE_SL_predict(inferencedata_normal)

RAE_loss_history_falls                        = model.RAE_predict(inferencedata_falls)
RAE_loss_history_normal                        = model.RAE_predict(inferencedata_normal)

HVRAE_loss_history_falls_normal = HVRAE_loss_history_falls + HVRAE_loss_history_normal
HVRAE_SL_loss_history_falls_normal = HVRAE_SL_loss_history_falls + HVRAE_SL_loss_history_normal
RAE_loss_history_falls_normal = RAE_loss_history_falls + RAE_loss_history_normal

# ----------------------------------------------------------------------------

# Cell 7
# --- DS1: find the actual "body hits ground" frame per GT fall ---
centroidZ_falls_np = np.array(centroidZ_history_falls)
drop_window = 5  # frames to look backward/forward
search_before = 10  # how far before GT to search
search_after = 15   # how far after GT to search

gt_falls_idx_sorted = sorted(gt_falls_idx)
gt_start_falls_ds1 = []
for gt_frame in gt_falls_idx_sorted:
    gt_frame = int(gt_frame)
    search_lo = max(drop_window, gt_frame - search_before)
    search_hi = min(len(centroidZ_falls_np) - drop_window - 1, gt_frame + search_after)

    best_score = -np.inf
    best_f = None
    for f in range(search_lo, search_hi + 1):
        if centroidZ_falls_np[f] >= 0.5:
            continue  # still upright, skip
        backward_drop = (centroidZ_falls_np[f - drop_window] - centroidZ_falls_np[f]) / drop_window
        forward_drop = (centroidZ_falls_np[f] - centroidZ_falls_np[f + drop_window]) / drop_window
        score = backward_drop - abs(forward_drop)
        if score > best_score:
            best_score = score
            best_f = f

    if best_f is not None:
        backward_frames = [centroidZ_falls_np[best_f - i] for i in range(drop_window, 0, -1)]
        backward_frames.append(centroidZ_falls_np[best_f])
        is_monotonic = all(backward_frames[i] >= backward_frames[i+1] for i in range(len(backward_frames)-1))
        if not is_monotonic:
            print(f"  WARNING: GT {gt_frame} -> hit_frame {best_f}: backward centroidZ is NOT monotonically decreasing")
            print(f"    backward centroidZ: {[f'{v:.3f}' for v in backward_frames]}")

        print(f"  GT {gt_frame} -> hit_ground frame {best_f} (score={best_score:.3f}, centroidZ={centroidZ_falls_np[best_f]:.3f})")
        gt_start_falls_ds1.append(best_f)
    else:
        print(f"  WARNING: GT {gt_frame} -> no valid hit_ground frame found (all candidates above 0.5m)")

gt_start_falls_ds1 = np.array(sorted(gt_start_falls_ds1))
print(f"\nDS1: {len(gt_start_falls_ds1)} hit-ground frames found from {len(gt_falls_idx_sorted)} GT falls")
print(f"Hit-ground frames: {gt_start_falls_ds1.tolist()}")
print()

# --- Visualize each DS1 fall with centroidZ and anomaly histories ---
for fi, gt_hit in enumerate(gt_start_falls_ds1):
    plot_fall_window(
        gt_frame=gt_hit,
        centroidZ_history=centroidZ_history_falls,
        loss_histories={
            "HVRAE": (HVRAE_loss_history_falls, "r"),
            "HVRAE_SL": (HVRAE_SL_loss_history_falls, "b"),
            "RAE": (RAE_loss_history_falls, "g"),
        },
        gt_label="gt_start_fall",
        title=f"DS1 fall {fi+1}/{len(gt_start_falls_ds1)}: hit_ground frame {int(gt_hit)} (centroidZ={centroidZ_falls_np[int(gt_hit)]:.3f})",
    )


# ----------------------------------------------------------------------------

# Cell 8
# Load inference dataset and the ground truth timesheet
inferencedata_file                      = project_path + 'data/DS2/DS2'
inferencedata, centroidZ_history, centroidVz_history = data_preproc().load_bin(inferencedata_file + '.npy', fortrain=False)
# Ground truth time index file exists
if os.path.exists(inferencedata_file + '.csv'):
    gt_falls_idx                        = np.genfromtxt(inferencedata_file + '.csv', delimiter=',').astype(int)
# Maybe this file doesn't contain any falls
else:
    gt_falls_idx                        = []

# Load the models
model                                   = autoencoder_mdl(model_dir = project_path + 'saved_model/')
HVRAE_loss_history                       = model.HVRAE_predict(inferencedata)
HVRAE_SL_loss_history                    = model.HVRAE_SL_predict(inferencedata)
RAE_loss_history                        = model.RAE_predict(inferencedata)



# ----------------------------------------------------------------------------

# Cell 9
# Create DS2_PREDICT: expand each GT fall to all adjacent frames with centroidZ < threshold
centroid_thr = 0.6
search_radius = 10
gt_falls_predict_idx = set()
gt_falls_predict_idx_firsts = set()
centroidZ_np = np.array(centroidZ_history)
n_labeled = 0
n_skipped = 0

for gt_frame in gt_falls_idx:
    current_fall_indexes = set()
    anchor = int(gt_frame)
    # print(f"frame index: {gt_frame}, centroid height: {centroidZ_np[anchor]:.3g}")
    print(f"gt_frame index: {anchor}")
    # If the GT frame itself isn't below threshold, search nearby for the closest one
    if centroidZ_np[anchor] > centroid_thr:
        found = False
        for offset in range(1, search_radius + 1):
            if anchor - offset >= 0 and centroidZ_np[anchor - offset] < centroid_thr:
                anchor = anchor - offset
                found = True
                break
            if anchor + offset < len(centroidZ_np) and centroidZ_np[anchor + offset] < centroid_thr:
                anchor = anchor + offset
                found = True
                break
        if found:
            print(f"  -> gt_frame {int(gt_frame)} centroidZ={centroidZ_np[int(gt_frame)]:.3f} > {centroid_thr}, shifted to {anchor} (offset={anchor - int(gt_frame):+d}, centroidZ={centroidZ_np[anchor]:.3f})")
        else:
            print(f"  -> gt_frame {int(gt_frame)} centroidZ={centroidZ_np[int(gt_frame)]:.3f} > {centroid_thr}, no frame below threshold within ±{search_radius} — SKIPPED")
            n_skipped += 1
            continue

    # Walk backward from anchor
    i = anchor
    while i >= 0 and centroidZ_np[i] < centroid_thr:
        current_fall_indexes.add(i)
        i -= 1
    # Walk forward from anchor
    i = anchor + 1
    while i < len(centroidZ_np) and centroidZ_np[i] < centroid_thr:
        current_fall_indexes.add(i)
        i += 1
    for index in current_fall_indexes:
        gt_falls_predict_idx.add(index)
    gt_falls_predict_idx_firsts.add(min(current_fall_indexes))
    n_labeled += 1

gt_falls_predict_idx = np.array(sorted(gt_falls_predict_idx))
np.savetxt(project_path + 'data/DS2/DS2_PREDICT.csv', gt_falls_predict_idx, fmt='%d', delimiter=',')
print(f"DS2_PREDICT: {n_labeled} falls labeled, {n_skipped} skipped, {len(gt_falls_predict_idx)} total frames")
print(f"Saved to {project_path + 'data/DS2/DS2_PREDICT.csv'}")

gt_falls_predict_idx_firsts = np.array(sorted(gt_falls_predict_idx_firsts))
np.savetxt(project_path + 'data/DS2/DS2_PREDICT_FIRSTS.csv', gt_falls_predict_idx_firsts, fmt='%d', delimiter=',')
print(f"DS2_PREDICT_FIRSTS: {n_labeled} falls labeled, {n_skipped} skipped, {len(gt_falls_predict_idx_firsts)} total frames")
print(f"Saved to {project_path + 'data/DS2/DS2_PREDICT_FIRSTS.csv'}")


# ----------------------------------------------------------------------------

# Cell 10
# --- DS2_START_FALLS: find the actual "body hits ground" frame per GT fall ---
centroidZ_np = np.array(centroidZ_history)
drop_window = 5  # frames to look backward/forward
search_before = 10  # how far before GT to search
search_after = 15   # how far after GT to search

gt_start_falls = []
for gt_frame in gt_falls_idx:
    gt_frame = int(gt_frame)
    search_lo = max(drop_window, gt_frame - search_before)
    search_hi = min(len(centroidZ_np) - drop_window - 1, gt_frame + search_after)

    best_score = -np.inf
    best_f = None
    for f in range(search_lo, search_hi + 1):
        if centroidZ_np[f] >= 0.5:
            continue  # still upright, skip
        backward_drop = (centroidZ_np[f - drop_window] - centroidZ_np[f]) / drop_window
        forward_drop = (centroidZ_np[f] - centroidZ_np[f + drop_window]) / drop_window
        score = backward_drop - abs(forward_drop)
        if score > best_score:
            best_score = score
            best_f = f

    if best_f is not None:
        # Sanity: check backward frames are monotonically decreasing
        backward_frames = [centroidZ_np[best_f - i] for i in range(drop_window, 0, -1)]
        backward_frames.append(centroidZ_np[best_f])
        is_monotonic = all(backward_frames[i] >= backward_frames[i+1] for i in range(len(backward_frames)-1))
        if not is_monotonic:
            print(f"  WARNING: GT {gt_frame} -> hit_frame {best_f}: backward centroidZ is NOT monotonically decreasing")
            print(f"    backward centroidZ: {[f'{v:.3f}' for v in backward_frames]}")

        print(f"  GT {gt_frame} -> hit_ground frame {best_f} (score={best_score:.3f}, centroidZ={centroidZ_np[best_f]:.3f})")
        gt_start_falls.append(best_f)
    else:
        print(f"  WARNING: GT {gt_frame} -> no valid hit_ground frame found (all candidates above 0.5m)")

gt_start_falls = np.array(sorted(gt_start_falls))
np.savetxt(project_path + 'data/DS2/DS2_START_FALLS.csv', gt_start_falls, fmt='%d', delimiter=',')
print(f"DS2_START_FALLS: {len(gt_start_falls)} falls, saved to data/DS2/DS2_START_FALLS.csv")

# ----------------------------------------------------------------------------

# Cell 11
# For performace evaluation
calculator                              = compute_metric()
HVRAE_tpr, HVRAE_fp_total                 = calculator.cal_roc(HVRAE_loss_history, centroidZ_history, gt_falls_idx)
HVRAE_SL_tpr, HVRAE_SL_fp_total           = calculator.cal_roc(HVRAE_SL_loss_history, centroidZ_history, gt_falls_idx)
RAE_tpr, RAE_fp_total                   = calculator.cal_roc(RAE_loss_history, centroidZ_history, gt_falls_idx)


# Plot Receiver operating characteristic (ROC) curves
plt.figure()
plt.xlim(-0.1, 10)
plt.xticks(np.arange(0, 11, 1))
plt.ylim(0.0, 1.1)
plt.scatter(HVRAE_fp_total, HVRAE_tpr, c='r')
plt.plot(HVRAE_fp_total, HVRAE_tpr, c='r', linewidth=2, label='HVRAE ROC')
plt.xlim(-0.1, 10)
plt.xticks(np.arange(0, 11, 1))
plt.ylim(0.0, 1.1)
plt.scatter(HVRAE_SL_fp_total, HVRAE_SL_tpr, c='b')
plt.plot(HVRAE_SL_fp_total, HVRAE_SL_tpr, c='b', linewidth=2, label='HVRAE_SL ROC')
plt.xlim(-0.1, 10)
plt.xticks(np.arange(0, 11, 1))
plt.ylim(0.0, 1.1)
plt.scatter(RAE_fp_total, RAE_tpr, c='g')
plt.plot(RAE_fp_total, RAE_tpr, c='g', linewidth=2, label='RAE ROC')
plt.legend(loc="lower right")
plt.xlabel("Number od False Alarms")
plt.ylabel("True Fall Detection Rate")
plt.savefig(inferencedata_file + '_ROC.png')
plt.show()

# ----------------------------------------------------------------------------

# Cell 12
# --- Visualize each GT fall (gt_start_falls) with centroidZ and anomaly histories ---
centroidZ_np = np.array(centroidZ_history)

print(f"Number of GT falls (gt_start_falls): {len(gt_start_falls)}")
print(f"GT hit-ground frames: {gt_start_falls.tolist()}")
print()

for fi, gt_hit in enumerate(gt_start_falls):
    plot_fall_window(
        gt_frame=gt_hit,
        centroidZ_history=centroidZ_history,
        loss_histories={
            "HVRAE": (HVRAE_loss_history, "r"),
            "HVRAE_SL": (HVRAE_SL_loss_history, "b"),
            "RAE": (RAE_loss_history, "g"),
        },
        gt_label="gt_start_fall",
        title=f"GT fall {fi+1}/{len(gt_start_falls)}: hit_ground frame {int(gt_hit)} (centroidZ={centroidZ_np[int(gt_hit)]:.3f})",
    )

# ----------------------------------------------------------------------------

# Cell 13
# Early prediction evaluation on DS2
gt_predict_frames = set(np.loadtxt(project_path + 'data/DS2/DS2_PREDICT.csv', dtype=int))
# gt_start_falls = set(np.loadtxt(project_path + 'data/DS2/DS2_START_FALLS.csv', dtype=int))
for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    HVRAE_ep_tpr, HVRAE_ep_fpr = calculator.cal_roc_anomaly(HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames)
    HVRAE_SL_ep_tpr, HVRAE_SL_ep_fpr = calculator.cal_roc_anomaly(HVRAE_SL_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames)
    RAE_ep_tpr, RAE_ep_fpr = calculator.cal_roc_anomaly(RAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames)

    plt.figure()
    plt.xlim(-0.1, 31)
    plt.xticks(np.arange(0, 32, 2))
    plt.ylim(0.0, 1.1)
    plt.scatter(HVRAE_ep_fpr, HVRAE_ep_tpr, c='r')
    plt.plot(HVRAE_ep_fpr, HVRAE_ep_tpr, c='r', linewidth=2, label='HVRAE')
    plt.scatter(HVRAE_SL_ep_fpr, HVRAE_SL_ep_tpr, c='b')
    plt.plot(HVRAE_SL_ep_fpr, HVRAE_SL_ep_tpr, c='b', linewidth=2, label='HVRAE_SL')
    plt.scatter(RAE_ep_fpr, RAE_ep_tpr, c='g')
    plt.plot(RAE_ep_fpr, RAE_ep_tpr, c='g', linewidth=2, label='RAE')
    plt.title(f'DS2 Early Predict ROC (anomaly sweep, gap={gap} frames)')
    plt.xlabel('Number of False Alarms')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='lower right')


    thresholds = np.arange(0.0, 10.0, 0.1)
    plt.figure()
    plt.xlim(0.0, 4.0)
    plt.xticks(np.arange(0, 5, 1))
    plt.ylim(0.0, 1.1)
    plt.plot(thresholds, HVRAE_ep_tpr, c='r', linewidth=2, label='HVRAE')
    plt.plot(thresholds, HVRAE_SL_ep_tpr, c='b', linewidth=2, label='HVRAE_SL')
    plt.plot(thresholds, RAE_ep_tpr, c='g', linewidth=2, label='RAE')
    plt.title(f'DS2 Early Predict TPR vs Anomaly Threshold (gap={gap} frames)')
    plt.xlabel('Anomaly Threshold')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='upper right')

    plt.figure()
    plt.xlim(0.0, 4.0)
    plt.xticks(np.arange(0, 5, 1))
    plt.plot(thresholds, HVRAE_ep_fpr, c='r', linewidth=2, label='HVRAE')
    plt.plot(thresholds, HVRAE_SL_ep_fpr, c='b', linewidth=2, label='HVRAE_SL')
    plt.plot(thresholds, RAE_ep_fpr, c='g', linewidth=2, label='RAE')
    plt.title(f'DS2 Early Predict FP Count vs Anomaly Threshold (gap={gap} frames)')
    plt.xlabel('Anomaly Threshold')
    plt.ylabel('Number of False Alarms')
    plt.legend(loc='upper right')

# ----------------------------------------------------------------------------

# Cell 14
# --- Find the largest anomaly threshold that gives exactly 2 FP per model/gap ---
thresholds = np.arange(0.0, 10.0, 0.1)
best_anomaly_thresholds = {}  # {(model_name, gap): threshold}

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    for model_name, loss_hist in [('HVRAE', HVRAE_loss_history),
                                   ('HVRAE_SL', HVRAE_SL_loss_history),
                                   ('RAE', RAE_loss_history)]:
        tpr, fpr = calculator.cal_roc_anomaly(loss_hist, centroidZ_history, gt_start_falls, gt_predict_frames)
        # Find all thresholds that give exactly 2 FP, pick the largest
        candidates = [thresholds[i] for i in range(len(fpr)) if fpr[i] == 2]
        if candidates:
            best_thr = max(candidates)
        else:
            # No threshold gives exactly 2 FP; find the largest threshold with FP <= 2
            candidates_leq = [thresholds[i] for i in range(len(fpr)) if fpr[i] <= 2]
            best_thr = min(candidates_leq) if candidates_leq else thresholds[-1]
            print(f"  WARNING: No threshold gives exactly 2 FP for {model_name} gap={gap}, using FP<=2 fallback: thr={best_thr:.1f}")
        best_anomaly_thresholds[(model_name, gap)] = best_thr
        # Find the TPR at this threshold
        thr_idx = int(round(best_thr / 0.1))
        print(f"gap={gap}, {model_name:10s}: best anomaly thr = {best_thr:.1f}, FP = {fpr[thr_idx]}, TPR = {tpr[thr_idx]:.2f}")

# ----------------------------------------------------------------------------

# Cell 15
# --- Centroid threshold sweep: drop vs radar velocity (HVRAE only) ---
centroidVz_numerical = numerical_velocity(centroidZ_history)
centroid_thresholds = np.arange(0.0, 1.5, 0.02)

linestyles = {'drop': '-', 'radar': '--'}

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    anom_thr = best_anomaly_thresholds[('HVRAE', gap)]

    results = {}
    for method_name, ls in linestyles.items():
        if method_name == 'drop':
            method_arg = 'drop'
            vz_arg = None
        else:
            method_arg = 'velocity'
            vz_arg = centroidVz_history

        tpr, fpr = calculator.cal_roc_centroid(
            HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
            method=method_arg, centroidVz_history=vz_arg,
            anomaly_thr=anom_thr,
        )
        results[method_name] = (tpr, fpr, ls, anom_thr)

    # Plot 1: ROC (FP vs TPR)
    plt.figure(figsize=(10, 6))
    plt.xlim(-0.1, 31)
    plt.xticks(np.arange(0, 32, 2))
    plt.ylim(0.0, 1.1)
    for method_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(fpr, tpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {method_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Early Predict ROC (centroid sweep, gap={gap} frames)')
    plt.xlabel('Number of False Alarms')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='lower right', fontsize='small')
    plt.tight_layout()

    # Plot 2: TPR vs centroid threshold
    plt.figure(figsize=(10, 6))
    plt.xlim(0.0, 1.5)
    plt.ylim(0.0, 1.1)
    for method_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(centroid_thresholds, tpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {method_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Early Predict TPR vs Centroid Threshold (gap={gap} frames)')
    plt.xlabel('Centroid Drop Threshold (m)')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

    # Plot 3: FP vs centroid threshold
    plt.figure(figsize=(10, 6))
    plt.xlim(0.0, 1.5)
    for method_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(centroid_thresholds, fpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {method_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Early Predict FP Count vs Centroid Threshold (gap={gap} frames)')
    plt.xlabel('Centroid Drop Threshold (m)')
    plt.ylabel('Number of False Alarms')
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

# ----------------------------------------------------------------------------

# Cell 16
# --- Weighted centroid threshold sweep (HVRAE only) ---
centroid_thresholds = np.arange(0.0, 1.5, 0.02)

weighted_configs = [
    ('radar', False, 1.0, 1.0),            # baseline: unweighted radar
    ('radar w=2,s=1.0', True, 1.0, 2.0),   # weighted power=2, scale=1.0
    ('radar w=2,s=1.5', True, 1.5, 2.0),   # weighted power=2, scale=1.5
]
linestyles_w = ['-', '--', ':']

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    anom_thr = best_anomaly_thresholds[('HVRAE', gap)]

    results = {}
    for (cfg_name, weighted, scale, power), ls in zip(weighted_configs, linestyles_w):
        tpr, fpr = calculator.cal_roc_centroid(
            HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
            method='velocity', centroidVz_history=centroidVz_history,
            anomaly_thr=anom_thr,
            weighted=weighted, weight_scale=scale, weight_power=power,
        )
        results[cfg_name] = (tpr, fpr, ls, anom_thr)

    # Plot 1: ROC (FP vs TPR)
    plt.figure(figsize=(10, 6))
    plt.xlim(-0.1, 31)
    plt.xticks(np.arange(0, 32, 2))
    plt.ylim(0.0, 1.1)
    for cfg_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(fpr, tpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {cfg_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Weighted Centroid Sweep ROC (gap={gap} frames)')
    plt.xlabel('Number of False Alarms')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='lower right', fontsize='small')
    plt.tight_layout()

    # Plot 2: TPR vs centroid threshold
    plt.figure(figsize=(10, 6))
    plt.xlim(0.0, 1.5)
    plt.ylim(0.0, 1.1)
    for cfg_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(centroid_thresholds, tpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {cfg_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Weighted TPR vs Centroid Threshold (gap={gap} frames)')
    plt.xlabel('Centroid Drop Threshold (m)')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

    # Plot 3: FP vs centroid threshold
    plt.figure(figsize=(10, 6))
    plt.xlim(0.0, 1.5)
    for cfg_name, (tpr, fpr, ls, anom_thr) in results.items():
        plt.plot(centroid_thresholds, fpr, color='r', linestyle=ls, linewidth=2,
                 label=f'HVRAE {cfg_name} (anom={anom_thr:.1f})')
    plt.title(f'DS2 Weighted FP vs Centroid Threshold (gap={gap} frames)')
    plt.xlabel('Centroid Drop Threshold (m)')
    plt.ylabel('Number of False Alarms')
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()

# ----------------------------------------------------------------------------

# Cell 17
# --- Velocity-based ROC evaluation on DS2 (HVRAE only) ---
centroidVz_numerical = numerical_velocity(centroidZ_history)

linestyles = {'drop': '-', 'radar': '--'}

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    for cz_thr in [0.2, 0.4, 0.6, 0.8]:
        plt.figure(figsize=(10, 6))

        for method_name, ls in linestyles.items():
            if method_name == 'drop':
                method_arg = 'drop'
                vz_arg = None
            else:
                method_arg = 'velocity'
                vz_arg = centroidVz_history

            tpr, fpr = calculator.cal_roc_anomaly(
                HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
                method=method_arg, centroidVz_history=vz_arg,
                centroidZ_thr=cz_thr,
            )
            plt.plot(fpr, tpr, color='r', linestyle=ls,
                     linewidth=2, label=f'HVRAE ({method_name})')

        plt.xlim(-0.1, 31)
        plt.xticks(np.arange(0, 32, 2))
        plt.ylim(0.0, 1.1)
        plt.title(f'DS2 Velocity ROC (anomaly sweep, gap={gap}, centroidZ_thr={cz_thr})')
        plt.xlabel('Number of False Alarms')
        plt.ylabel('True Fall Detection Rate')
        plt.legend(loc='lower right', fontsize='small')
        plt.tight_layout()
        plt.show()

# ----------------------------------------------------------------------------

# Cell 18
# --- Weighted velocity-based ROC (HVRAE only) ---

weighted_configs = [
    ('backward-drop',                  'drop',     False, 1.0, 1.0, 'k'),
    ('Vz-projection p=1,s=1.5',       'velocity', False, 1.0, 1.0, 'y'),
    ('Vz-projection w p=1.5,s=3',     'velocity', True,  3,   1.5, 'r'),
    ('Vz-projection w p=1,s=3.0',     'velocity', True,  3.0, 1.0, 'b'),
    ('Vz-projection w p=2,s=2.0',     'velocity', True,  2.0, 2.0, 'c'),
    ('Vz-projection w p=1,s=3.5',     'velocity', True,  3.5, 1.0, 'g'),
    ('Vz-projection w p=2,s=1.5',     'velocity', True,  1.5, 2.0, 'm'),
]

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    for cz_thr in [0.2, 0.4, 0.6, 0.8]:
        plt.figure(figsize=(10, 6))

        for cfg_name, method_arg, weighted, scale, power, color in weighted_configs:
            vz_arg = centroidVz_history if method_arg == 'velocity' else None
            tpr, fpr = calculator.cal_roc_anomaly(
                HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
                method=method_arg, centroidVz_history=vz_arg,
                centroidZ_thr=cz_thr,
                weighted=weighted, weight_scale=scale, weight_power=power,
            )
            plt.plot(fpr, tpr, color=color, linestyle='-',
                     linewidth=2, label=f'HVRAE ({cfg_name})')

        plt.xlim(-0.1, 31)
        plt.xticks(np.arange(0, 32, 2))
        plt.ylim(0.0, 1.1)
        plt.title(f'DS2 Weighted ROC (anomaly sweep, gap={gap}, centroidZ_thr={cz_thr})')
        plt.xlabel('Number of False Alarms')
        plt.ylabel('True Fall Detection Rate')
        plt.legend(loc='lower right', fontsize='small')
        plt.tight_layout()
        plt.show()



# ----------------------------------------------------------------------------

# Cell 19
# --- Combined comparison plot (selected configs, one plot per gap) ---
combined_configs_06 = [
    ('MVP-Algorithm p=2,s=1.5,cz=0.6',  'velocity', True,  1.5, 2.0, 0.6, 'm'),
    ('MVP-Algorithm p=1,s=3.5,cz=0.6',  'velocity', True,  3.5, 1.0, 0.6, 'g'),
    ('MVP-Algorithm p=1.5,s=4,cz=0.6',  'velocity', True,  4.0, 1.5, 0.6, 'c'),
    ('MVP-Algorithm p=0,s=0,cz=0.6',  'velocity',       True, 0.0, 0.0, 0.6, 'b'),
    ('Basic-Algorithm cZ=0.6',       'drop',     False, 1.0, 1.0, 0.6, 'k'),
    ('Basic-Algorithm cZ=0.4',       'drop',     False, 1.0, 1.0, 0.4, 'r'),
]

combined_configs_08 = [
    ('MVP-Algorithm p=2,s=1.5,cz=0.8',  'velocity', True,  1.5, 2.0, 0.8, 'm'),
    ('MVP-Algorithm p=1,s=3.5,cz=0.8',  'velocity', True,  3.5, 1.0, 0.8, 'g'),
    ('MVP-Algorithm p=1.5,s=4,cz=0.8',  'velocity', True,  4.0, 1.5, 0.8, 'c'),
    ('MVP-Algorithm p=0,s=0,cz=0.8',  'velocity', True,  0.0, 0.0, 0.8, 'b'),
    ('Basic-Algorithm cZ=0.6',       'drop',     False, 1.0, 1.0, 0.6, 'k'),
    ('Basic-Algorithm cZ=0.4',       'drop',     False, 1.0, 1.0, 0.4, 'r'),
]
combined_configs_list = [combined_configs_06, combined_configs_08]


for cfg_set in combined_configs_list:
  for gap in [2]:
      calculator = compute_metric_early_predict(prediction_gap=gap)
      plt.figure(figsize=(10, 6))

      for cfg_name, method_arg, weighted, scale, power, cz_thr, color in cfg_set:
          vz_arg = centroidVz_history if method_arg == 'velocity' else None
          tpr, fpr = calculator.cal_roc_anomaly(
              HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
              method=method_arg, centroidVz_history=vz_arg,
              centroidZ_thr=cz_thr,
              weighted=weighted, weight_scale=scale, weight_power=power,
          )
          plt.plot(fpr, tpr, color=color, linestyle='-',
                  linewidth=2, label=f'{cfg_name}')

      plt.xlim(-0.1, 14)
      plt.xticks(np.arange(0, 14, 1))
      plt.ylim(0.0, 1.1)
      plt.title(f'TPR vs Number Of False Alarms')
      plt.xlabel('Number of False Alarms')
      plt.ylabel('True Fall Detection Rate (Recall)')
      plt.legend(loc='lower right', fontsize='small')
      plt.tight_layout()
      plt.show()

# ----------------------------------------------------------------------------

# Cell 20
# --- ROC: Velocity vs Drop detection methods (gap=2) ---
calculator = compute_metric_early_predict(prediction_gap=2)
plt.figure(figsize=(10, 6))

for cfg_name, method_arg, weighted, scale, power, cz_thr, color in combined_configs_06:
    vz_arg = centroidVz_history if method_arg == 'velocity' else None
    tpr, fpr = calculator.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method=method_arg, centroidVz_history=vz_arg,
        centroidZ_thr=cz_thr,
        weighted=weighted, weight_scale=scale, weight_power=power,
    )
    plt.plot(fpr, tpr, color=color, linestyle='-',
             linewidth=2, label=f'HVRAE ({cfg_name})')

plt.xlim(-0.1, 31)
plt.xticks(np.arange(0, 32, 2))
plt.ylim(0.0, 1.1)
plt.title('DS2 Early Fall Prediction: Velocity vs Drop Detection ROC (Anomaly Threshold Sweep, gap=2)')
plt.xlabel('Number of False Alarms')
plt.ylabel('True Fall Detection Rate')
plt.legend(loc='lower right', fontsize='small')
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------

# Cell 21
# --- Milestone 3 Demo: Fall Classifier (comment out after first run) ---
demo_gap = 2

# Sweep anomaly threshold to find one that maximizes weighted_only count
best_thr, best_count = 0.08, 0
for thr in np.arange(0.1, 2.01, 0.05):
    calc_tmp = compute_metric_early_predict(prediction_gap=demo_gap)
    d_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr,
        centroidZ_thr=0.6, method='drop',
    )
    v_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr,
        centroidZ_thr=0.6, method='velocity',
        centroidVz_history=centroidVz_history,
        weighted=True, weight_scale=3.5, weight_power=1.0,
    )
    vu_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr,
        centroidZ_thr=0.6, method='velocity',
        centroidVz_history=centroidVz_history,
        weighted=False,
    )
    d_tp, _, _ = calc_tmp.find_tpfpfn(d_dets, gt_start_falls, gt_predict_frames)
    v_tp, _, _ = calc_tmp.find_tpfpfn(v_dets, gt_start_falls, gt_predict_frames)
    vu_tp, _, _ = calc_tmp.find_tpfpfn(vu_dets, gt_start_falls, gt_predict_frames)
    v_tp_set_tmp = set(v_tp)
    # Constraint: weighted velocity must have <= 15 FN
    v_fn_count = len([i for i in range(len(gt_start_falls)) if i not in v_tp_set_tmp])
    if v_fn_count > 15:
        continue
    w_only = len([i for i in range(len(gt_start_falls))
                  if i in v_tp_set_tmp and i not in set(vu_tp) and i not in set(d_tp)])
    if w_only > best_count:
        best_count = w_only
        best_thr = thr

anomaly_thr = best_thr
print(f"Best anomaly_thr: {anomaly_thr:.2f} (weighted_only={best_count})")

# Run full classification at best threshold
calc = compute_metric_early_predict(prediction_gap=demo_gap)

drop_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='drop',
)
vel_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='velocity',
    centroidVz_history=centroidVz_history,
    weighted=True, weight_scale=3.5, weight_power=1.0,
)
vel_unw_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='velocity',
    centroidVz_history=centroidVz_history,
    weighted=False,
)

drop_tp, drop_fp, drop_fn = calc.find_tpfpfn(drop_dets, gt_start_falls, gt_predict_frames)
vel_tp, vel_fp, vel_fn = calc.find_tpfpfn(vel_dets, gt_start_falls, gt_predict_frames)
vel_unw_tp, vel_unw_fp, vel_unw_fn = calc.find_tpfpfn(vel_unw_dets, gt_start_falls, gt_predict_frames)
drop_tp_set, vel_tp_set, vel_unw_tp_set = set(drop_tp), set(vel_tp), set(vel_unw_tp)

# Classify each GT fall by detection outcome
weighted_only_falls = []  # weighted velocity TP, unweighted velocity FN, drop FN
velocity_only_falls = []  # any velocity TP (weighted or unweighted), drop FN
drop_only_falls = []      # drop TP, both velocity FN
both_tp_falls = []        # drop TP and weighted velocity TP
neither_falls = []        # all three FN

for idx in range(len(gt_start_falls)):
    in_drop = idx in drop_tp_set
    in_vel = idx in vel_tp_set
    in_vel_unw = idx in vel_unw_tp_set
    entry = (idx, int(gt_start_falls[idx]))
    if in_vel and not in_vel_unw and not in_drop:
        weighted_only_falls.append(entry)
    elif (in_vel or in_vel_unw) and not in_drop:
        velocity_only_falls.append(entry)
    elif in_drop and not in_vel and not in_vel_unw:
        drop_only_falls.append(entry)
    elif in_drop and (in_vel or in_vel_unw):
        both_tp_falls.append(entry)
    else:
        neither_falls.append(entry)

print(f"Weighted-vel only TP: {len(weighted_only_falls)} \u2014 {weighted_only_falls}")
print(f"Velocity-only TP:     {len(velocity_only_falls)} \u2014 {velocity_only_falls}")
print(f"Drop-only TP:         {len(drop_only_falls)} \u2014 {drop_only_falls}")
print(f"Both TP:              {len(both_tp_falls)} \u2014 {both_tp_falls}")
print(f"Neither (all FN):     {len(neither_falls)} \u2014 {neither_falls}")

print(f"\nDrop method:              {len(drop_tp)} TP / {len(drop_fp)} FP / {len(drop_fn)} FN")
print(f"Velocity weighted (s=3.5): {len(vel_tp)} TP / {len(vel_fp)} FP / {len(vel_fn)} FN")
print(f"Velocity unweighted:       {len(vel_unw_tp)} TP / {len(vel_unw_fp)} FP / {len(vel_unw_fn)} FN")

# ----------------------------------------------------------------------------

# Cell 22
# --- Milestone 3 Demo ---
# Use the first weighted-only fall from the classifier cell above
DEMO_FALL_IDX = weighted_only_falls[0][0]
demo_gap = 2
# anomaly_thr is set by the classifier cell above

gt_hit = int(gt_start_falls[DEMO_FALL_IDX])
calc = compute_metric_early_predict(prediction_gap=demo_gap)

# --- Run all three methods ---
drop_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='drop',
)
vel_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='velocity',
    centroidVz_history=centroidVz_history,
    weighted=True, weight_scale=3.5, weight_power=1.0,
)

# Find first detected frame near gt_hit for each method
drop_near = sorted([d for d in drop_dets if gt_hit - 30 <= d <= gt_hit + 30])
vel_near = sorted([d for d in vel_dets if gt_hit - 30 <= d <= gt_hit + 30])

# Build labeled detections (first detected frame only, per method)
labeled = []
if drop_near:
    labeled.append((drop_near[0], "blue", f"Drop first={drop_near[0]}"))
if vel_near:
    labeled.append((vel_near[0], "magenta", f"MVP first={vel_near[0]}"))

plot_fall_window(
    gt_frame=gt_hit,
    centroidZ_history=centroidZ_history,
    loss_histories={"Anomaly Score": (HVRAE_loss_history, "r")},
    gt_label="gt_start_fall",
    title="Basic vs MVP prediction",
    subtitle=f"gap={demo_gap}, eff_anomaly_thr={anomaly_thr}, centroidZ_thr=0.6, scale=3.5, power=1.0",
    threshold_line=anomaly_thr,
    labeled_detections=labeled,
    save_path=os.path.join(project_path, 'data', 'DS2', 'milestone3_demo.png'),
)

# TP/FN classification for this specific fall
drop_tp, _, drop_fn = calc.find_tpfpfn(drop_dets, gt_start_falls, gt_predict_frames)
vel_tp, _, vel_fn = calc.find_tpfpfn(vel_dets, gt_start_falls, gt_predict_frames)

print(f"\n--- Summary (gt_frame={gt_hit}, gap={demo_gap}, anomaly_thr={anomaly_thr}) ---")
print(f"Drop:             {'TP' if DEMO_FALL_IDX in set(drop_tp) else 'FN'}  first detection: {drop_near[0] if drop_near else 'none'}")
print(f"Vel-weighted:     {'TP' if DEMO_FALL_IDX in set(vel_tp) else 'FN'}  first detection: {vel_near[0] if vel_near else 'none'}")

# ----------------------------------------------------------------------------

# Cell 23
# --- Compare radar (centroidZ_thr=0.4) vs drop (centroidZ_thr=0.6) ---
centroidVz_numerical = numerical_velocity(centroidZ_history)

colors = {'HVRAE': 'r', 'HVRAE_SL': 'b', 'RAE': 'g'}
loss_histories = {
    'HVRAE': HVRAE_loss_history,
    'HVRAE_SL': HVRAE_SL_loss_history,
    'RAE': RAE_loss_history,
}

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    plt.figure(figsize=(10, 6))

    for model_name, loss_hist in loss_histories.items():
        # drop with centroidZ_thr=0.6
        tpr_drop, fpr_drop = calculator.cal_roc_anomaly(
            loss_hist, centroidZ_history, gt_start_falls, gt_predict_frames,
            method='drop', centroidZ_thr=0.6,
        )
        plt.plot(fpr_drop, tpr_drop, color=colors[model_name], linestyle='-',
                 linewidth=2, label=f'{model_name} drop (cZ=0.6)')

        # radar velocity with centroidZ_thr=0.4
        tpr_radar, fpr_radar = calculator.cal_roc_anomaly(
            loss_hist, centroidZ_history, gt_start_falls, gt_predict_frames,
            method='velocity', centroidVz_history=centroidVz_history,
            centroidZ_thr=0.4,
        )
        plt.plot(fpr_radar, tpr_radar, color=colors[model_name], linestyle='--',
                 linewidth=2, label=f'{model_name} radar (cZ=0.4)')

    plt.xlim(-0.1, 31)
    plt.xticks(np.arange(0, 32, 2))
    plt.ylim(0.0, 1.1)
    plt.title(f'Drop (cZ=0.6) vs Radar (cZ=0.4), gap={gap}')
    plt.xlabel('Number of False Alarms')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='lower right', fontsize='small', ncol=2)
    plt.tight_layout()
    plt.show()

# ----------------------------------------------------------------------------

# Cell 24
# # --- Estimated vs actual centroidZ around GT falls ---
# centroidVz_numerical = numerical_velocity(centroidZ_history)
# centroidZ_np = np.array(centroidZ_history)

# for gap in [1, 2, 3]:
#     for fi, gt_hit in enumerate(gt_start_falls):
#         gt_hit = int(gt_hit)
#         margin = 30
#         plot_lo = max(0, gt_hit - margin)
#         plot_hi = min(len(centroidZ_history), gt_hit + margin + 1)
#         frames = np.arange(plot_lo, plot_hi)

#         actual_Z = centroidZ_np[plot_lo:plot_hi]

#         # Estimated Z using radar Vz
#         est_radar = np.array([
#             centroidZ_np[f] + centroidVz_history[f] * gap * 0.1
#             for f in range(plot_lo, plot_hi)
#         ])

#         # Estimated Z using numerical Vz
#         est_numerical = np.array([
#             centroidZ_np[f] + centroidVz_numerical[f] * gap * 0.1
#             for f in range(plot_lo, plot_hi)
#         ])

#         fig, ax = plt.subplots(figsize=(12, 4))
#         ax.plot(frames, actual_Z, 'k-', linewidth=2, label='Actual centroidZ')
#         ax.plot(frames, est_radar, 'r--', linewidth=1.5, label=f'Est. (radar Vz, gap={gap})')
#         ax.plot(frames, est_numerical, 'b:', linewidth=1.5, label=f'Est. (numerical Vz, gap={gap})')
#         ax.axvline(x=gt_hit, color='orange', linestyle='--', linewidth=2, label=f'GT fall={gt_hit}')
#         ax.axhline(y=0.6, color='gray', linestyle='--', alpha=0.5, label='centroidZ thr=0.6')
#         ax.set_xlabel('Frame')
#         ax.set_ylabel('CentroidZ (m)')
#         ax.set_title(f'GT fall {fi+1}/{len(gt_start_falls)}: frame {gt_hit}, gap={gap}')
#         ax.legend(loc='upper right', fontsize='small')
#         plt.tight_layout()
#         plt.show()

# ----------------------------------------------------------------------------

# Cell 25
# --- Fall signal overview (single GT fall) ---
fall_idx = 0  # which GT fall to visualize
gt_hit = int(gt_start_falls[fall_idx])
plot_fall_window(
    gt_frame=gt_hit,
    centroidZ_history=centroidZ_history,
    loss_histories={"HVRAE": (HVRAE_loss_history, "r")},
    centroidVz_histories={"CentroidVz (radar)": (centroidVz_history, "b")},
    right_axis="velocity",
    gt_label="gt_start_fall",
    title=f"Fall Signal Overview (GT fall frame {gt_hit})",
)

# ----------------------------------------------------------------------------

# Cell 26
# --- Weighted Velocity Fall Detail ---
demo_gap = 2
frame_duration = 0.1
weight_scale = 3.5
weight_power = 1.0
win_len = 10
margin = 15
# anomaly_thr is set by the classifier sweep in Cell 21

gt_hit = int(gt_start_falls[DEMO_FALL_IDX])
end_win = gt_hit - demo_gap
start_win = end_win - (win_len - 1)
estimated_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * demo_gap * frame_duration
Z_ref = centroidZ_history[start_win]
ratio = max(0, (Z_ref - estimated_Z) / Z_ref) if Z_ref > 0 else 0
weight = 1 + weight_scale * (ratio ** weight_power)
anom_idx = end_win - (win_len - 1)
anomaly_score = HVRAE_loss_history[anom_idx] if 0 <= anom_idx < len(HVRAE_loss_history) else 0
effective_thr = anomaly_thr / weight

labeled = [
    (start_win, "green", f"win_start={start_win}"),
    (end_win, "cyan", f"win_end={end_win}"),
]
pred_frame = end_win + demo_gap

plot_fall_window(
    gt_frame=gt_hit,
    centroidZ_history=centroidZ_history,
    loss_histories={"Anomaly Score": (HVRAE_loss_history, "r")},
    right_axis="anomaly",
    gt_label="gt_start_fall",
    plot_margin=margin,
    labeled_detections=labeled,
    predicted_point=(pred_frame, estimated_Z, f"predicted Z={estimated_Z:.2f}m"),
    threshold_line=[
        (anomaly_thr, "gray", f"anomaly_thr={anomaly_thr:.2f}"),
        (effective_thr, "purple", f"effective_thr={effective_thr:.3f}"),
    ],
    title="MVP Algorithm Deep Look",
    subtitle=(f"gap={demo_gap}, "
              f"weight={weight:.2f} (s={weight_scale}, p={weight_power}), "
              f"anomaly_thr={anomaly_thr:.2f}, effective_thr={effective_thr:.3f}, anomaly@win={anomaly_score:.3f}"),
)

# ----------------------------------------------------------------------------

# Cell 27
plt.figure()
plt.ylim(0.0, 2.2)
plt.xlabel("Time in Seconds")
time_step = np.arange(0, len(centroidZ_history[100:1000]))*0.1 # 0.1 seconds per frame
plt.plot(time_step, centroidZ_history[100:1000], linewidth=2, label='Centroid Height')
plt.plot(time_step, HVRAE_loss_history[100:1000], linewidth=2, label='Anomaly Level')
plt.legend(loc="upper right")
plt.title('HVRAE Results')
plt.show()

plt.figure()
plt.ylim(0.0, 2.2)
plt.xlabel("Time in Seconds")
time_step = np.arange(0, len(centroidZ_history[100:1000]))*0.1 # 0.1 seconds per frame
plt.plot(time_step, centroidZ_history[100:1000], linewidth=2, label='Centroid Height')
plt.plot(time_step, HVRAE_SL_loss_history[100:1000], linewidth=2, label='Anomaly Level')
plt.legend(loc="upper right")
plt.title('HVRAE_SL Results')
plt.show()

plt.figure()
plt.ylim(0.0, 2.2)
plt.xlabel("Time in Seconds")
time_step = np.arange(0, len(centroidZ_history[100:1000]))*0.1 # 0.1 seconds per frame
plt.plot(time_step, centroidZ_history[100:1000], linewidth=2, label='Centroid Height')
plt.plot(time_step, RAE_loss_history[100:1000], linewidth=2, label='Anomaly Level')
plt.legend(loc="upper right")
plt.title('RAE Results')
plt.show()


# Combined plot: centroidZ + all loss histories
plt.figure(figsize=(14, 5))
plt.ylim(0.0, 2.2)
plt.xlabel("Time in Seconds")
time_step = np.arange(0, len(centroidZ_history[100:1000]))*0.1
plt.plot(time_step, centroidZ_history[100:1000], linewidth=2, label='Centroid Height', c='k')
plt.plot(time_step, HVRAE_loss_history[100:1000], linewidth=2, label='HVRAE', c='r')
plt.plot(time_step, HVRAE_SL_loss_history[100:1000], linewidth=2, label='HVRAE_SL', c='b')
plt.plot(time_step, RAE_loss_history[100:1000], linewidth=2, label='RAE', c='g')
plt.legend(loc="upper right")
plt.title('All Models vs Centroid Height (frames 100-1000)')
plt.show()
top_four_HVRAE = local_maxima_top_n(HVRAE_loss_history, n=4, window=15)
top_four_HVRAE_SL = local_maxima_top_n(HVRAE_SL_loss_history, n=4, window=15)
top_four_RAE = local_maxima_top_n(RAE_loss_history, n=4, window=15)
print("------------------")
print(f"top four values HVRAE: {top_four_HVRAE}")
print(f"top four values HVRAE_SL: {top_four_HVRAE_SL}")
print(f"top four values RAE: {top_four_RAE}")
print("------------------")

# ----------------------------------------------------------------------------

# Cell 28
# --- Debug: GT falls missed by HVRAE but caught by HVRAE_SL ---
# Run detection at fixed thresholds for both models, compute TP/FP/FN,
# then find GT falls that HVRAE misses (FN) but HVRAE_SL catches (TP).
# For each such fall, print aligned anomaly scores and plot a local view
# of centroidZ + both models' causally-aligned anomaly around the GT frame.
debug_threshold = 0.7
debug_centroidZ_thr = 0.6
debug_calculator = compute_metric_early_predict(prediction_gap=1, lower_bound=5)

hvrae_detected, _ = debug_calculator.detect_falls(HVRAE_loss_history, centroidZ_history, debug_threshold, debug_centroidZ_thr)
hvrae_sl_detected, _ = debug_calculator.detect_falls(HVRAE_SL_loss_history, centroidZ_history, debug_threshold, debug_centroidZ_thr)

hvrae_tp, hvrae_fp, hvrae_fn = debug_calculator.find_tpfpfn(hvrae_detected, gt_start_falls, gt_predict_frames)
hvrae_sl_tp, hvrae_sl_fp, hvrae_sl_fn = debug_calculator.find_tpfpfn(hvrae_sl_detected, gt_start_falls, gt_predict_frames)

print(f"HVRAE:    TP={len(hvrae_tp)}, FP={len(hvrae_fp)}, FN={len(hvrae_fn)}")
print(f"HVRAE_SL: TP={len(hvrae_sl_tp)}, FP={len(hvrae_sl_fp)}, FN={len(hvrae_sl_fn)}")

# GT falls missed by HVRAE but caught by HVRAE_SL
hvrae_fn_set = set(hvrae_fn)
hvrae_sl_tp_gt_firsts = set(gt_start_falls[i] for i in hvrae_sl_tp)
missed_by_hvrae_caught_by_sl = sorted(hvrae_fn_set & hvrae_sl_tp_gt_firsts)

print(f"\nGT falls missed by HVRAE but caught by HVRAE_SL: {len(missed_by_hvrae_caught_by_sl)}")
print(f"Frame indices: {missed_by_hvrae_caught_by_sl}")

for gt_first in missed_by_hvrae_caught_by_sl:
    # Print debug info
    z_at_gt = centroidZ_history[gt_first]
    win_start = max(0, gt_first - 9)
    z_drop = centroidZ_history[win_start] - centroidZ_history[gt_first]
    print(f"\n--- GT fall at frame {gt_first} ---")
    print(f"  centroidZ at gt_first: {z_at_gt:.3f}")
    print(f"  centroidZ drop (10-frame window): {z_drop:.3f}")

    # Aligned anomaly: for frame i, the causal anomaly is loss_history[i - (win_len-1)]
    # Show anomaly values for frames [gt_first - 15, gt_first + 15], aligned
    win_len = 10
    anom_lo = max(0, gt_first - 15 - (win_len - 1))
    anom_hi = min(len(HVRAE_loss_history), gt_first + 16 - (win_len - 1))
    frame_lo = anom_lo + (win_len - 1)
    frame_hi = anom_hi + (win_len - 1)
    frames_range = list(range(frame_lo, frame_hi))
    gt_offset = gt_first - frame_lo  # position of gt_first in the printed list
    # Build pointer line: spaces for each entry, arrow under gt_first
    pointer_parts = []
    for idx, f_idx in enumerate(frames_range):
        entry_str = f'{HVRAE_loss_history[anom_lo + idx]:.2f}'
        if f_idx == gt_first:
            pointer_parts.append('^GT'.center(len(entry_str) + 4))
        else:
            pointer_parts.append(' ' * (len(entry_str) + 4))
    pointer_line = ''.join(pointer_parts)
    print(f"  HVRAE    anomaly (aligned, frames {frame_lo}-{frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[anom_lo:anom_hi]]}")
    print(f"  HVRAE_SL anomaly (aligned, frames {frame_lo}-{frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_SL_loss_history[anom_lo:anom_hi]]}")
    print(f"  frame indices:                          {frames_range}")
    print(f"                                          {pointer_line}")

    # Plot local view
    plot_fall_window(
        gt_frame=gt_first,
        centroidZ_history=centroidZ_history,
        loss_histories={
            "HVRAE (aligned)": (HVRAE_loss_history, "r"),
            "HVRAE_SL (aligned)": (HVRAE_SL_loss_history, "b"),
        },
        gt_label="GT first",
        threshold_line=debug_threshold,
        title=f"GT fall at frame {gt_first}: missed by HVRAE, caught by HVRAE_SL",
    )

# ----------------------------------------------------------------------------

# Cell 29
# --- Debug: HVRAE false positives not present in HVRAE_SL ---
# Re-cluster detections to get actual frame indices per cluster
hvrae_clusters = cluster_detections(hvrae_detected)
hvrae_sl_clusters = cluster_detections(hvrae_sl_detected)

# Get FP cluster indices from find_tpfpfn results
# hvrae_fp = cluster indices that are FP
hvrae_fp_clusters = [hvrae_clusters[i] for i in hvrae_fp]
hvrae_sl_fp_clusters = [hvrae_sl_clusters[i] for i in hvrae_sl_fp]

# For each HVRAE FP cluster, check if HVRAE_SL has a cluster overlapping the same region
# Use the first detection in each cluster as a representative frame
hvrae_only_fp = [c for c in hvrae_fp_clusters if not cluster_overlaps(c, hvrae_sl_fp_clusters)]

print(f"HVRAE FP clusters: {len(hvrae_fp_clusters)}")
print(f"HVRAE FP clusters NOT in HVRAE_SL: {len(hvrae_only_fp)}")

win_len = 10
for ci, cluster in enumerate(hvrae_only_fp):
    rep_frame = cluster[0]  # first detection in cluster
    print(f"\n--- HVRAE-only FP cluster {ci}, detections at frames {cluster} ---")
    print(f"  centroidZ at first det: {centroidZ_history[rep_frame]:.3f}")

    # Aligned anomaly prints: for frame i, anomaly = loss_history[i - (win_len-1)]
    print_lo = max(0, rep_frame - 15 - (win_len - 1))
    print_hi = min(len(HVRAE_loss_history), rep_frame + 16 - (win_len - 1))
    print_frame_lo = print_lo + (win_len - 1)
    print_frame_hi = print_hi + (win_len - 1)
    frames_range = list(range(print_frame_lo, print_frame_hi))
    pointer_parts = []
    for f_idx in frames_range:
        if f_idx == rep_frame:
            pointer_parts.append(' ^DET '.center(8))
        else:
            pointer_parts.append(' ' * 8)
    print(f"  HVRAE    anomaly (aligned, frames {print_frame_lo}-{print_frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[print_lo:print_hi]]}")
    print(f"  HVRAE_SL anomaly (aligned, frames {print_frame_lo}-{print_frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_SL_loss_history[print_lo:print_hi]]}")
    print(f"  frame indices: {frames_range}")
    print(f"                 {''.join(pointer_parts)}")

    # Plot
    plot_fall_window(
        gt_frame=rep_frame,
        centroidZ_history=centroidZ_history,
        loss_histories={
            "HVRAE (aligned)": (HVRAE_loss_history, "r"),
            "HVRAE_SL (aligned)": (HVRAE_SL_loss_history, "b"),
        },
        gt_label="first det",
        threshold_line=debug_threshold,
        title=f"HVRAE-only FP cluster {ci} (first det at frame {rep_frame})",
    )

# ----------------------------------------------------------------------------

# Cell 30
# --- Debug: HVRAE_SL false positives not present in HVRAE ---
hvrae_sl_only_fp = [c for c in hvrae_sl_fp_clusters if not cluster_overlaps(c, hvrae_fp_clusters)]

print(f"HVRAE_SL FP clusters: {len(hvrae_sl_fp_clusters)}")
print(f"HVRAE_SL FP clusters NOT in HVRAE: {len(hvrae_sl_only_fp)}")

win_len = 10
for ci, cluster in enumerate(hvrae_sl_only_fp):
    rep_frame = cluster[0]
    print(f"\n--- HVRAE_SL-only FP cluster {ci}, detections at frames {cluster} ---")
    print(f"  centroidZ at first det: {centroidZ_history[rep_frame]:.3f}")

    # Plot
    plot_fall_window(
        gt_frame=rep_frame,
        centroidZ_history=centroidZ_history,
        loss_histories={
            "HVRAE (aligned)": (HVRAE_loss_history, "r"),
            "HVRAE_SL (aligned)": (HVRAE_SL_loss_history, "b"),
        },
        gt_label="first det",
        threshold_line=debug_threshold,
        title=f"HVRAE_SL-only FP cluster {ci} (first det at frame {rep_frame})",
    )

# ----------------------------------------------------------------------------

# Cell 31
# --- Debug: per-fall TP/FN disagreement between weighted-velocity configs and drop (HVRAE) ---
# All configs use compute_metric_early_predict on HVRAE. The 'drop' config (plain centroidZ-drop
# trigger) is the baseline; each weighted-'velocity' config (velocity extrapolation + weighted
# anomaly) is compared against it in BOTH directions.
# Per config: sweep the anomaly threshold, print a top-5 table ranked by the velocity config's
# TPR/FP, then render the per-fall prints/plots at the single threshold that maximizes the number
# of GT falls the velocity config catches but drop misses.
debug_centroidZ_thr = 0.6
prediction_gap = 2
calc = compute_metric_early_predict(prediction_gap=prediction_gap, lower_bound=5)

# (weight_scale, weight_power) configs for weighted-velocity detection
velocity_configs = [(3.5, 1.0), (1.5, 2.0), (1.0, 1.0)]
sweep = np.arange(0.1, 2.01, 0.05)
n_gt = len(gt_start_falls)
win_len = 10

config_results = {}  # (scale, power) -> selected threshold + detections/fp, reused by the next cell


def _tpfpfn_at(thr, scale, power):
    """Run drop + weighted-velocity detection at one anomaly threshold and return both tpfpfn."""
    drop_det, _ = calc.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, debug_centroidZ_thr, method='drop')
    vel_det, _ = calc.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, debug_centroidZ_thr,
        method='velocity', centroidVz_history=centroidVz_history,
        weighted=True, weight_scale=scale, weight_power=power)
    drop_tp, drop_fp, drop_fn = calc.find_tpfpfn(drop_det, gt_start_falls, gt_predict_frames)
    vel_tp, vel_fp, vel_fn = calc.find_tpfpfn(vel_det, gt_start_falls, gt_predict_frames)
    return (drop_det, drop_tp, drop_fp, drop_fn), (vel_det, vel_tp, vel_fp, vel_fn)


for scale, power in velocity_configs:
    config_label = f"velocity (scale={scale}, power={power})"
    print(f"\n================ {config_label} vs drop (TP/FN) ================")

    # Sweep the anomaly threshold, recording per-threshold stats
    rows = []
    for thr in sweep:
        (_, drop_tp, drop_fp, drop_fn), (_, vel_tp, vel_fp, vel_fn) = _tpfpfn_at(thr, scale, power)
        drop_tp_frames = set(int(gt_start_falls[i]) for i in drop_tp)
        drop_fn_frames = set(int(f) for f in drop_fn)
        vel_tp_frames = set(int(gt_start_falls[i]) for i in vel_tp)
        vel_fn_frames = set(int(f) for f in vel_fn)
        vtpr = len(vel_tp) / n_gt
        vfp = len(vel_fp)
        ratio = (vtpr / vfp) if vfp > 0 else (float('inf') if vtpr > 0 else 0.0)
        rows.append({
            'thr': float(thr), 'vtp': len(vel_tp), 'vfp': vfp, 'vfn': len(vel_fn),
            'vtpr': vtpr, 'ratio': ratio, 'dtp': len(drop_tp), 'dfp': len(drop_fp),
            'vonly': len(drop_fn_frames & vel_tp_frames),
            'donly': len(vel_fn_frames & drop_tp_frames),
        })

    # Top-5 thresholds by velocity TPR/FP
    top5 = sorted(rows, key=lambda r: r['ratio'], reverse=True)[:5]
    print(f"Top-5 thresholds by velocity TPR/FP:")
    print(f"{'thr':>5} {'vTP':>4} {'vFP':>4} {'vFN':>4} {'vTPR':>6} {'TPR/FP':>7} {'dTP':>4} {'dFP':>4} {'vOnly':>6} {'dOnly':>6}")
    for r in top5:
        print(f"{r['thr']:>5.2f} {r['vtp']:>4} {r['vfp']:>4} {r['vfn']:>4} {r['vtpr']:>6.3f} {r['ratio']:>7.3f} {r['dtp']:>4} {r['dfp']:>4} {r['vonly']:>6} {r['donly']:>6}")

    # Threshold for the per-fall debug: maximize GT falls velocity catches that drop misses
    best_row = max(rows, key=lambda r: (r['vonly'], -r['thr']))
    best_thr = best_row['thr']
    print(f"\nThreshold for per-fall debug (max GT falls caught by velocity, missed by drop): "
          f"{best_thr:.2f} (vOnly={best_row['vonly']})")

    # Recompute detections / tpfpfn at the chosen threshold and stash for the FP cell
    (drop_detected, drop_tp, drop_fp, drop_fn), (vel_detected, vel_tp, vel_fp, vel_fn) = \
        _tpfpfn_at(best_thr, scale, power)
    config_results[(scale, power)] = {
        'best_thr': best_thr,
        'drop_detected': drop_detected, 'drop_fp': drop_fp,
        'vel_detected': vel_detected, 'vel_fp': vel_fp,
    }

    # Disagreement sets in GT-frame space
    drop_tp_frames = set(int(gt_start_falls[i]) for i in drop_tp)
    drop_fn_frames = set(int(f) for f in drop_fn)
    vel_tp_frames = set(int(gt_start_falls[i]) for i in vel_tp)
    vel_fn_frames = set(int(f) for f in vel_fn)
    caught_by_vel_only = sorted(drop_fn_frames & vel_tp_frames)   # drop misses, velocity catches
    caught_by_drop_only = sorted(vel_fn_frames & drop_tp_frames)  # velocity misses, drop catches

    print(f"drop:     TP={len(drop_tp)}, FP={len(drop_fp)}, FN={len(drop_fn)}")
    print(f"velocity: TP={len(vel_tp)}, FP={len(vel_fp)}, FN={len(vel_fn)}")
    print(f"GT falls missed by drop but caught by velocity: {len(caught_by_vel_only)} -> {caught_by_vel_only}")
    print(f"GT falls missed by velocity but caught by drop: {len(caught_by_drop_only)} -> {caught_by_drop_only}")

    for direction, gt_frames in [(f"missed by drop, caught by {config_label}", caught_by_vel_only),
                                 (f"missed by {config_label}, caught by drop", caught_by_drop_only)]:
        for gt_first in gt_frames:
            # Print debug info
            z_at_gt = centroidZ_history[gt_first]
            win_start = max(0, gt_first - 9)
            z_drop = centroidZ_history[win_start] - centroidZ_history[gt_first]
            print(f"\n--- GT fall at frame {gt_first} ({direction}) ---")
            print(f"  centroidZ at gt_first: {z_at_gt:.3f}")
            print(f"  centroidZ drop (10-frame window): {z_drop:.3f}")

            # Aligned anomaly: for frame i, the causal anomaly is loss_history[i - (win_len-1)]
            anom_lo = max(0, gt_first - 15 - (win_len - 1))
            anom_hi = min(len(HVRAE_loss_history), gt_first + 16 - (win_len - 1))
            frame_lo = anom_lo + (win_len - 1)
            frame_hi = anom_hi + (win_len - 1)
            frames_range = list(range(frame_lo, frame_hi))
            pointer_parts = []
            for idx, f_idx in enumerate(frames_range):
                entry_str = f'{HVRAE_loss_history[anom_lo + idx]:.2f}'
                if f_idx == gt_first:
                    pointer_parts.append('^GT'.center(len(entry_str) + 4))
                else:
                    pointer_parts.append(' ' * (len(entry_str) + 4))
            pointer_line = ''.join(pointer_parts)
            print(f"  HVRAE anomaly (aligned, frames {frame_lo}-{frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[anom_lo:anom_hi]]}")
            print(f"  frame indices:                          {frames_range}")
            print(f"                                          {pointer_line}")

            # Plot local view (single HVRAE anomaly trace)
            plot_fall_window(
                gt_frame=gt_first,
                centroidZ_history=centroidZ_history,
                loss_histories={"HVRAE (aligned)": (HVRAE_loss_history, "r")},
                gt_label="GT first",
                threshold_line=best_thr,
                title=f"GT fall {gt_first} [{config_label}]: {direction}",
            )

# ----------------------------------------------------------------------------

# Cell 32
# --- Debug: false-positive disagreement between weighted-velocity configs and drop (HVRAE) ---
# Reuses each config's detections at the threshold chosen in the previous cell (config_results), so
# cells 31/32 examine the same operating point per config. Both sides are early-predict, so FP are
# cluster indices into each side's own clustering; cluster_overlaps finds FPs unique to one side.
win_len = 10
for (scale, power), res in config_results.items():
    config_label = f"velocity (scale={scale}, power={power})"
    drop_detected, drop_fp = res['drop_detected'], res['drop_fp']
    vel_detected, vel_fp = res['vel_detected'], res['vel_fp']

    drop_clusters = cluster_detections(drop_detected)
    drop_fp_clusters = [drop_clusters[i] for i in drop_fp]
    vel_clusters = cluster_detections(vel_detected)
    vel_fp_clusters = [vel_clusters[i] for i in vel_fp]

    # FPs raised by one side but not overlapping any FP of the other
    vel_only_fp = [c for c in vel_fp_clusters if not cluster_overlaps(c, drop_fp_clusters)]
    drop_only_fp = [c for c in drop_fp_clusters if not cluster_overlaps(c, vel_fp_clusters)]

    print(f"\n================ {config_label} vs drop (FP, thr={res['best_thr']:.2f}) ================")
    print(f"{config_label} FP clusters: {len(vel_fp_clusters)}, drop FP clusters: {len(drop_fp_clusters)}")
    print(f"{config_label}-only FP (not in drop): {len(vel_only_fp)}")
    print(f"drop-only FP (not in {config_label}): {len(drop_only_fp)}")

    for direction, fp_clusters in [(f"{config_label}-only", vel_only_fp), ("drop-only", drop_only_fp)]:
        for ci, cluster in enumerate(fp_clusters):
            rep_frame = cluster[0]  # first detection in cluster
            print(f"\n--- {direction} FP cluster {ci}, detections at frames {cluster} ---")
            print(f"  centroidZ at first det: {centroidZ_history[rep_frame]:.3f}")

            # Aligned anomaly prints: for frame i, anomaly = loss_history[i - (win_len-1)]
            print_lo = max(0, rep_frame - 15 - (win_len - 1))
            print_hi = min(len(HVRAE_loss_history), rep_frame + 16 - (win_len - 1))
            print_frame_lo = print_lo + (win_len - 1)
            print_frame_hi = print_hi + (win_len - 1)
            frames_range = list(range(print_frame_lo, print_frame_hi))
            pointer_parts = []
            for f_idx in frames_range:
                if f_idx == rep_frame:
                    pointer_parts.append(' ^DET '.center(8))
                else:
                    pointer_parts.append(' ' * 8)
            print(f"  HVRAE anomaly (aligned, frames {print_frame_lo}-{print_frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[print_lo:print_hi]]}")
            print(f"  frame indices: {frames_range}")
            print(f"                 {''.join(pointer_parts)}")

            # Plot
            plot_fall_window(
                gt_frame=rep_frame,
                centroidZ_history=centroidZ_history,
                loss_histories={"HVRAE (aligned)": (HVRAE_loss_history, "r")},
                gt_label="first det",
                threshold_line=res['best_thr'],
                title=f"{direction} FP cluster {ci} (first det at frame {rep_frame})",
            )

# ----------------------------------------------------------------------------

# Cell 33
# --- Cell A: acceleration history + sanity check (gap=2, HVRAE) ---
# Second-order kinematics. centroidAz is a causal backward quadratic fit to centroidZ
# (Az = 2c of Z(tau)=a+b*tau+c*tau^2), in m/s^2. This single signal drives method='accel'.
centroidAz_history = quadratic_acceleration(centroidZ_history, win=5)

# Sanity: around the first GT fall the downward-accel onset (Az going strongly negative)
# should PRECEDE the centroidZ drop, with a positive impact spike at/after landing.
fall_idx = 0
gt_hit = int(gt_start_falls[fall_idx])
plot_fall_window(
    gt_frame=gt_hit,
    centroidZ_history=centroidZ_history,
    loss_histories={"HVRAE": (HVRAE_loss_history, "r")},
    centroidVz_histories={"centroidAz (m/s^2)": (centroidAz_history, "g")},
    right_axis="velocity",   # Az drawn on the right-hand axis
    gt_label="gt_start_fall",
    title=f"Acceleration sanity: GT fall frame {gt_hit} (Az onset precedes the drop)",
)


# ----------------------------------------------------------------------------

# Cell 34
# --- Cell B: accel ROC sweep (anomaly-threshold sweep, gap=2, HVRAE) ---
gap = 2
calc = compute_metric_early_predict(prediction_gap=gap)
MVP = dict(weighted=True, weight_scale=3.5, weight_power=1.0)  # fixed weighted-velocity baseline

# (1) Sweep accel_thr to pick small/medium/large gate levels: report best TPR achievable at <=2 FP.
print("accel_thr sweep (gap=2, centroidZ_thr=0.6, anomaly threshold swept internally):")
for at in np.arange(0.0, 9.01, 0.5):
    tpr, fpr = calc.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method='accel', centroidVz_history=centroidVz_history,
        centroidAz_history=centroidAz_history, accel_thr=(at if at > 0 else None),
        centroidZ_thr=0.6, **MVP)
    cand = [tpr[i] for i in range(len(fpr)) if fpr[i] <= 2]
    print(f"  accel_thr={at:4.1f} (~{at/9.8:.2f} g): max TPR @<=2 FP = {max(cand) if cand else 0.0:.3f}")

# Gate levels reused by Cells C/D/E/F (refine from the sweep above if needed).
ACCEL_THR_LEVELS = {'small': 2.0, 'medium': 4.0, 'large': 6.0}

# (2) ROC comparison: drop / weighted-velocity (MVP) / accel #1-only / accel #1+#2 (3 gate levels).
for cz_thr in [0.4, 0.6, 0.8]:
    plt.figure(figsize=(10, 6))
    tpr, fpr = calc.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method='drop', centroidZ_thr=cz_thr)
    plt.plot(fpr, tpr, 'k-', linewidth=2, label='drop')

    tpr, fpr = calc.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method='velocity', centroidVz_history=centroidVz_history, centroidZ_thr=cz_thr, **MVP)
    plt.plot(fpr, tpr, 'b--', linewidth=2, label='weighted-velocity (MVP)')

    tpr, fpr = calc.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method='accel', centroidVz_history=centroidVz_history,
        centroidAz_history=centroidAz_history, accel_thr=None, centroidZ_thr=cz_thr, **MVP)
    plt.plot(fpr, tpr, 'g-', linewidth=2, label='accel #1 (no gate)')

    for (name, at), color in zip(ACCEL_THR_LEVELS.items(), ['c', 'm', 'r']):
        tpr, fpr = calc.cal_roc_anomaly(
            HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
            method='accel', centroidVz_history=centroidVz_history,
            centroidAz_history=centroidAz_history, accel_thr=at, centroidZ_thr=cz_thr, **MVP)
        plt.plot(fpr, tpr, color=color, linewidth=2, label=f'accel #1+#2 (thr {name}={at})')

    plt.xlim(-0.1, 31)
    plt.xticks(np.arange(0, 32, 2))
    plt.ylim(0.0, 1.1)
    plt.title(f'DS2 Accel ROC (anomaly sweep, gap={gap}, centroidZ_thr={cz_thr})')
    plt.xlabel('Number of False Alarms')
    plt.ylabel('True Fall Detection Rate')
    plt.legend(loc='lower right', fontsize='small')
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------

# Cell 35
# --- Cell C: classifier — which GT falls does accel catch that weighted-velocity misses? (gap=2) ---
demo_gap = 2
accel_thr = ACCEL_THR_LEVELS['medium']
MVP = dict(weighted=True, weight_scale=3.5, weight_power=1.0)

# Sweep anomaly threshold to maximize accel-only count (accel TP, weighted-velocity FN),
# subject to accel FN <= 15 (mirrors the Cell-21 constraint).
best_thr, best_count = 0.1, -1
for thr in np.arange(0.1, 2.01, 0.05):
    calc_tmp = compute_metric_early_predict(prediction_gap=demo_gap)
    v_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, centroidZ_thr=0.6,
        method='velocity', centroidVz_history=centroidVz_history, **MVP)
    a_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, centroidZ_thr=0.6,
        method='accel', centroidVz_history=centroidVz_history,
        centroidAz_history=centroidAz_history, accel_thr=accel_thr, **MVP)
    v_tp, _, _ = calc_tmp.find_tpfpfn(v_dets, gt_start_falls, gt_predict_frames)
    a_tp, _, a_fn = calc_tmp.find_tpfpfn(a_dets, gt_start_falls, gt_predict_frames)
    if len(a_fn) > 15:
        continue
    a_only = len(set(a_tp) - set(v_tp))
    if a_only > best_count:
        best_count, best_thr = a_only, thr

anomaly_thr = best_thr
print(f"Best anomaly_thr: {anomaly_thr:.2f} (accel_only={best_count}, accel_thr={accel_thr})")

# Classify each GT fall at the chosen threshold.
calc = compute_metric_early_predict(prediction_gap=demo_gap)
drop_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr, centroidZ_thr=0.6, method='drop')
vel_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr, centroidZ_thr=0.6,
    method='velocity', centroidVz_history=centroidVz_history, **MVP)
acc_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr, centroidZ_thr=0.6,
    method='accel', centroidVz_history=centroidVz_history,
    centroidAz_history=centroidAz_history, accel_thr=accel_thr, **MVP)

drop_tp, drop_fp, drop_fn = calc.find_tpfpfn(drop_dets, gt_start_falls, gt_predict_frames)
vel_tp, vel_fp, vel_fn = calc.find_tpfpfn(vel_dets, gt_start_falls, gt_predict_frames)
acc_tp, acc_fp, acc_fn = calc.find_tpfpfn(acc_dets, gt_start_falls, gt_predict_frames)
drop_s, vel_s, acc_s = set(drop_tp), set(vel_tp), set(acc_tp)

accel_only, mvp_only, both_tp, neither = [], [], [], []
for idx in range(len(gt_start_falls)):
    ia, iv = idx in acc_s, idx in vel_s
    entry = (idx, int(gt_start_falls[idx]))
    if ia and not iv:
        accel_only.append(entry)
    elif iv and not ia:
        mvp_only.append(entry)
    elif ia and iv:
        both_tp.append(entry)
    else:
        neither.append(entry)

print(f"Accel-only TP (accel catches, MVP misses): {len(accel_only)} — {accel_only}")
print(f"MVP-only TP  (MVP catches, accel misses):  {len(mvp_only)} — {mvp_only}")
print(f"Both TP:                                   {len(both_tp)} — {both_tp}")
print(f"Neither (both FN):                         {len(neither)} — {neither}")
print(f"\nDrop:             {len(drop_tp)} TP / {len(drop_fp)} FP / {len(drop_fn)} FN")
print(f"Weighted-velocity: {len(vel_tp)} TP / {len(vel_fp)} FP / {len(vel_fn)} FN")
print(f"Accel (thr={accel_thr}): {len(acc_tp)} TP / {len(acc_fp)} FP / {len(acc_fn)} FN")


# ----------------------------------------------------------------------------

# Cell 36
# --- Cell D: milestone demo — MVP vs Accel first detection on an accel-only fall (gap=2) ---
# Uses accel_only / vel_dets / acc_dets / anomaly_thr / accel_thr from Cell C.
DEMO_FALL_IDX = (accel_only[0][0] if accel_only else
                 (both_tp[0][0] if both_tp else 0))
demo_gap = 2
gt_hit = int(gt_start_falls[DEMO_FALL_IDX])

vel_near = sorted([d for d in vel_dets if gt_hit - 30 <= d <= gt_hit + 30])
acc_near = sorted([d for d in acc_dets if gt_hit - 30 <= d <= gt_hit + 30])

labeled = []
if vel_near:
    labeled.append((vel_near[0], "blue", f"MVP first={vel_near[0]}"))
if acc_near:
    labeled.append((acc_near[0], "magenta", f"Accel first={acc_near[0]}"))

# Second-order predicted point at the decision frame end_win = gt_hit - gap.
end_win = gt_hit - demo_gap
t = demo_gap * 0.1
az_used = min(max(centroidAz_history[end_win], -9.8), 9.8)
est_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * t + 0.5 * az_used * t ** 2
gate_lo = max(0, end_win - 5)
az_min_recent = min(centroidAz_history[gate_lo:end_win + 1])

plot_fall_window(
    gt_frame=gt_hit,
    centroidZ_history=centroidZ_history,
    loss_histories={"Anomaly Score": (HVRAE_loss_history, "r")},
    gt_label="gt_start_fall",
    title="MVP vs Accel prediction",
    subtitle=(f"gap={demo_gap}, anomaly_thr={anomaly_thr:.2f}, accel_thr={accel_thr}, "
              f"Az@end={centroidAz_history[end_win]:.2f}, min Az(recent)={az_min_recent:.2f}"),
    threshold_line=anomaly_thr,
    labeled_detections=labeled,
    predicted_point=(end_win + demo_gap, est_Z, f"2nd-order predicted Z={est_Z:.2f}m"),
    save_path=os.path.join(project_path, 'data', 'DS2', 'accel_demo.png'),
)

print(f"--- Demo fall idx={DEMO_FALL_IDX}, gt_frame={gt_hit}, gap={demo_gap} ---")
print(f"MVP   first detection: {vel_near[0] if vel_near else 'none'}")
print(f"Accel first detection: {acc_near[0] if acc_near else 'none'}")
print(f"2nd-order predicted Z @frame {end_win + demo_gap}: {est_Z:.3f} m  (Az@end={centroidAz_history[end_win]:.2f})")


# ----------------------------------------------------------------------------

# Cell 37
# --- Cell E: per-fall TP/FN disagreement — accel configs vs fixed weighted-velocity (3.5,1.0) ---
# Mirrors Cell 31. Baseline = weighted velocity (scale=3.5, power=1.0), FIXED for every accel config.
# Accel grid = 3 (weight_scale, weight_power) x 3 accel_thr (small/medium/large) = 9 configs.
# Per config: sweep anomaly threshold, print a top-5 table ranked by accel TPR/FP, then render the
# per-fall prints/plots at the threshold that maximizes GT falls accel catches but velocity misses.
debug_centroidZ_thr = 0.6
prediction_gap = 2
calc = compute_metric_early_predict(prediction_gap=prediction_gap, lower_bound=5)

scale_power_configs = [(3.5, 1.0), (1.5, 2.0), (1.0, 1.0)]
accel_levels = ACCEL_THR_LEVELS  # {'small':..,'medium':..,'large':..}
sweep = np.arange(0.1, 2.01, 0.05)
n_gt = len(gt_start_falls)
win_len = 10

config_results = {}  # (scale, power, accel_thr) -> threshold + detections/fp, reused by Cell F


def _tpfpfn_at(thr, scale, power, accel_thr):
    """Fixed weighted-velocity (3.5,1.0) baseline + one accel config at a single anomaly threshold."""
    vel_det, _ = calc.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, debug_centroidZ_thr,
        method='velocity', centroidVz_history=centroidVz_history,
        weighted=True, weight_scale=3.5, weight_power=1.0)
    acc_det, _ = calc.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr, debug_centroidZ_thr,
        method='accel', centroidVz_history=centroidVz_history,
        centroidAz_history=centroidAz_history,
        weighted=True, weight_scale=scale, weight_power=power, accel_thr=accel_thr)
    vel = calc.find_tpfpfn(vel_det, gt_start_falls, gt_predict_frames)
    acc = calc.find_tpfpfn(acc_det, gt_start_falls, gt_predict_frames)
    return (vel_det,) + vel, (acc_det,) + acc


for scale, power in scale_power_configs:
    for lvl, accel_thr in accel_levels.items():
        config_label = f"accel(scale={scale}, power={power}, thr={lvl}={accel_thr})"
        print(f"\n================ {config_label} vs weighted-velocity(3.5,1.0) (TP/FN) ================")

        rows = []
        for thr in sweep:
            (_, v_tp, v_fp, v_fn), (_, a_tp, a_fp, a_fn) = _tpfpfn_at(thr, scale, power, accel_thr)
            v_tp_frames = set(int(gt_start_falls[i]) for i in v_tp)
            v_fn_frames = set(int(f) for f in v_fn)
            a_tp_frames = set(int(gt_start_falls[i]) for i in a_tp)
            a_fn_frames = set(int(f) for f in a_fn)
            atpr = len(a_tp) / n_gt
            afp = len(a_fp)
            ratio = (atpr / afp) if afp > 0 else (float('inf') if atpr > 0 else 0.0)
            rows.append({
                'thr': float(thr), 'atp': len(a_tp), 'afp': afp, 'afn': len(a_fn),
                'atpr': atpr, 'ratio': ratio, 'vtp': len(v_tp), 'vfp': len(v_fp),
                'aonly': len(v_fn_frames & a_tp_frames),
                'vonly': len(a_fn_frames & v_tp_frames),
            })

        top5 = sorted(rows, key=lambda r: r['ratio'], reverse=True)[:5]
        print("Top-5 thresholds by accel TPR/FP:")
        print(f"{'thr':>5} {'aTP':>4} {'aFP':>4} {'aFN':>4} {'aTPR':>6} {'TPR/FP':>7} {'vTP':>4} {'vFP':>4} {'aOnly':>6} {'vOnly':>6}")
        for r in top5:
            print(f"{r['thr']:>5.2f} {r['atp']:>4} {r['afp']:>4} {r['afn']:>4} {r['atpr']:>6.3f} {r['ratio']:>7.3f} {r['vtp']:>4} {r['vfp']:>4} {r['aonly']:>6} {r['vonly']:>6}")

        best_row = max(rows, key=lambda r: (r['aonly'], -r['thr']))
        best_thr = best_row['thr']
        print(f"\nThreshold for per-fall debug (max GT falls caught by accel, missed by velocity): "
              f"{best_thr:.2f} (aOnly={best_row['aonly']})")

        (vel_detected, v_tp, v_fp, v_fn), (acc_detected, a_tp, a_fp, a_fn) = \
            _tpfpfn_at(best_thr, scale, power, accel_thr)
        config_results[(scale, power, accel_thr)] = {
            'best_thr': best_thr,
            'vel_detected': vel_detected, 'vel_fp': v_fp,
            'acc_detected': acc_detected, 'acc_fp': a_fp,
        }

        v_tp_frames = set(int(gt_start_falls[i]) for i in v_tp)
        v_fn_frames = set(int(f) for f in v_fn)
        a_tp_frames = set(int(gt_start_falls[i]) for i in a_tp)
        a_fn_frames = set(int(f) for f in a_fn)
        caught_by_accel_only = sorted(v_fn_frames & a_tp_frames)
        caught_by_vel_only = sorted(a_fn_frames & v_tp_frames)

        print(f"weighted-velocity: TP={len(v_tp)}, FP={len(v_fp)}, FN={len(v_fn)}")
        print(f"accel:             TP={len(a_tp)}, FP={len(a_fp)}, FN={len(a_fn)}")
        print(f"GT falls missed by velocity but caught by accel: {len(caught_by_accel_only)} -> {caught_by_accel_only}")
        print(f"GT falls missed by accel but caught by velocity: {len(caught_by_vel_only)} -> {caught_by_vel_only}")

        for direction, gt_frames in [(f"missed by velocity, caught by {config_label}", caught_by_accel_only),
                                     (f"missed by {config_label}, caught by velocity", caught_by_vel_only)]:
            for gt_first in gt_frames:
                z_at_gt = centroidZ_history[gt_first]
                win_start = max(0, gt_first - 9)
                z_drop = centroidZ_history[win_start] - centroidZ_history[gt_first]
                print(f"\n--- GT fall at frame {gt_first} ({direction}) ---")
                print(f"  centroidZ at gt_first: {z_at_gt:.3f}")
                print(f"  centroidZ drop (10-frame window): {z_drop:.3f}")

                anom_lo = max(0, gt_first - 15 - (win_len - 1))
                anom_hi = min(len(HVRAE_loss_history), gt_first + 16 - (win_len - 1))
                frame_lo = anom_lo + (win_len - 1)
                frame_hi = anom_hi + (win_len - 1)
                frames_range = list(range(frame_lo, frame_hi))
                print(f"  HVRAE anomaly (aligned, frames {frame_lo}-{frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[anom_lo:anom_hi]]}")
                print(f"  centroidAz    (per-frame, frames {frame_lo}-{frame_hi-1}): {[f'{centroidAz_history[f]:.1f}' for f in frames_range]}")
                print(f"  frame indices:                          {frames_range}")

                plot_fall_window(
                    gt_frame=gt_first,
                    centroidZ_history=centroidZ_history,
                    loss_histories={"HVRAE (aligned)": (HVRAE_loss_history, "r")},
                    gt_label="GT first",
                    threshold_line=best_thr,
                    title=f"GT fall {gt_first} [{config_label}]: {direction}",
                )


# ----------------------------------------------------------------------------

# Cell 38
# --- Cell F: false-positive disagreement — accel configs vs fixed weighted-velocity (3.5,1.0) ---
# Mirrors Cell 32. Reuses each config's best_thr detections from config_results (Cell E), so cells
# E/F share one operating point per config. Both sides are early-predict, so FP are cluster indices
# into each side's own clustering; cluster_overlaps finds FPs unique to one side.
win_len = 10
for (scale, power, accel_thr), res in config_results.items():
    config_label = f"accel(scale={scale}, power={power}, thr={accel_thr})"
    vel_detected, vel_fp = res['vel_detected'], res['vel_fp']
    acc_detected, acc_fp = res['acc_detected'], res['acc_fp']

    vel_clusters = cluster_detections(vel_detected)
    vel_fp_clusters = [vel_clusters[i] for i in vel_fp]
    acc_clusters = cluster_detections(acc_detected)
    acc_fp_clusters = [acc_clusters[i] for i in acc_fp]

    acc_only_fp = [c for c in acc_fp_clusters if not cluster_overlaps(c, vel_fp_clusters)]
    vel_only_fp = [c for c in vel_fp_clusters if not cluster_overlaps(c, acc_fp_clusters)]

    print(f"\n================ {config_label} vs weighted-velocity(3.5,1.0) (FP, thr={res['best_thr']:.2f}) ================")
    print(f"accel FP clusters: {len(acc_fp_clusters)}, velocity FP clusters: {len(vel_fp_clusters)}")
    print(f"accel-only FP (not in velocity): {len(acc_only_fp)}")
    print(f"velocity-only FP (not in accel): {len(vel_only_fp)}")

    for direction, fp_clusters in [(f"{config_label}-only", acc_only_fp), ("velocity-only", vel_only_fp)]:
        for ci, cluster in enumerate(fp_clusters):
            rep_frame = cluster[0]
            print(f"\n--- {direction} FP cluster {ci}, detections at frames {cluster} ---")
            print(f"  centroidZ at first det: {centroidZ_history[rep_frame]:.3f}")

            print_lo = max(0, rep_frame - 15 - (win_len - 1))
            print_hi = min(len(HVRAE_loss_history), rep_frame + 16 - (win_len - 1))
            print_frame_lo = print_lo + (win_len - 1)
            print_frame_hi = print_hi + (win_len - 1)
            frames_range = list(range(print_frame_lo, print_frame_hi))
            print(f"  HVRAE anomaly (aligned, frames {print_frame_lo}-{print_frame_hi-1}): {[f'{v:.2f}' for v in HVRAE_loss_history[print_lo:print_hi]]}")
            print(f"  centroidAz    (per-frame, frames {print_frame_lo}-{print_frame_hi-1}): {[f'{centroidAz_history[f]:.1f}' for f in frames_range]}")
            print(f"  frame indices: {frames_range}")

            plot_fall_window(
                gt_frame=rep_frame,
                centroidZ_history=centroidZ_history,
                loss_histories={"HVRAE (aligned)": (HVRAE_loss_history, "r")},
                gt_label="first det",
                threshold_line=res['best_thr'],
                title=f"{direction} FP cluster {ci} (first det at frame {rep_frame})",
            )
