# Cell 1
!nvidia-smi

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
# ===== SETUP: imports + classes (data_preproc, autoencoder_mdl, compute_metric, compute_metric_early_predict) + numerical_velocity / quadratic_acceleration =====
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


# ---- Composable detection-method tokens ----
# A detection "method" is a '+'-joined set of orthogonal component tokens parsed by
# parse_method(). Bare '' / 'none' / 'drop' is the base detector (raw centroidZ drop +
# binary anomaly check). Tokens:
#   velocity_weight     -- candidate adds Vz*t; anomaly threshold weighted by the drop-ratio
#   accel_extrapolation -- candidate adds 0.5*clip(Az)*t**2 (and that term enters the ratio)
#   accel_gate          -- candidate filter: require min Az over the recent window <= -accel_thr
#   accel_weight        -- anomaly threshold weighted by acceleration severity (min Az)
#   clf_weight          -- anomaly threshold weighted by a supervised onset probability (clf_score_history[j])
# See acceleration_method.md for the full component algebra.
ALLOWED_TOKENS = {'velocity_weight', 'accel_extrapolation', 'accel_gate', 'accel_weight', 'clf_weight'}
CANONICAL_ORDER = ['velocity_weight', 'accel_extrapolation', 'accel_gate', 'accel_weight', 'clf_weight']


def parse_method(method):
    """Parse a '+'-joined method string into a set of active component tokens.

    '' / 'none' / 'drop' -> empty set (the base raw-drop detector). Any token not in
    ALLOWED_TOKENS raises ValueError (fail-fast; old method names are intentionally rejected).
    """
    toks = set()
    for raw in str(method).split('+'):
        tok = raw.strip()
        if tok in ('', 'none', 'drop'):
            continue
        if tok not in ALLOWED_TOKENS:
            raise ValueError(
                f"unknown method token {tok!r}; allowed: {sorted(ALLOWED_TOKENS)} "
                f"(or 'drop'/'none'/'' for the base)")
        toks.add(tok)
    return toks


def canonical_method(method):
    """Canonical '+'-joined string for a method (tokens sorted by CANONICAL_ORDER).

    Order-independent, so 'accel_weight+velocity_weight' and 'velocity_weight+accel_weight'
    map to the same key. Empty -> 'drop'. Use for cache keys and labels.
    """
    toks = parse_method(method)
    if not toks:
        return 'drop'
    return '+'.join(t for t in CANONICAL_ORDER if t in toks)


class compute_metric_early_predict:
    def __init__(self, prediction_gap, lower_bound=5):
        self.prediction_gap = prediction_gap
        self.lower_bound = lower_bound

    def detect_falls(self, loss_history, centroidZ_history, threshold, centroidZ_thr=0.6, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, weight_scale=1.0, weight_power=1.0, accel_thr=2.0, g_clamp=9.8, scale_accel=0.0, clf_score_history=None, scale_clf=0.0, return_scores=False):
        assert len(loss_history) == len(centroidZ_history), "ERROR: The length of loss history is different than the length of centroidZ history!"
        toks = parse_method(method)
        use_vel = 'velocity_weight' in toks
        use_accel_ex = 'accel_extrapolation' in toks
        use_gate = 'accel_gate' in toks
        use_accel_wt = 'accel_weight' in toks
        use_clf_wt = 'clf_weight' in toks
        if use_vel:
            assert centroidVz_history is not None, "centroidVz_history required for the velocity_weight token"
        if use_accel_ex or use_gate or use_accel_wt:
            assert centroidAz_history is not None, "centroidAz_history required for accel_extrapolation/accel_gate/accel_weight tokens"
        if use_clf_wt:
            assert clf_score_history is not None, "clf_score_history required for the clf_weight token"
        seq_len                 = len(loss_history)
        win_len                 = 10
        centroidZ_dropthres     = centroidZ_thr
        t                       = self.prediction_gap * frame_duration
        i                       = win_len - 1
        detected_falls_idx      = []
        while i < seq_len:
            start_win = i - (win_len - 1)
            end_win = i
            # Candidate (drop test): velocity_weight adds Vz*t; accel_extrapolation adds 0.5*Az*t**2.
            estimated_Z = centroidZ_history[end_win]
            if use_vel:
                estimated_Z += centroidVz_history[end_win] * t
            if use_accel_ex:
                az_used = min(max(centroidAz_history[end_win], -g_clamp), g_clamp)
                estimated_Z += 0.5 * az_used * t ** 2
            drop_ok = centroidZ_history[start_win] - estimated_Z >= centroidZ_dropthres
            # accel_gate filter: a fall-like downward Az near the decision frame (accel_thr=None passes).
            if use_gate and accel_thr is not None:
                gate_lo = max(0, end_win - self.lower_bound)
                drop_ok = drop_ok and (min(centroidAz_history[gate_lo:end_win + 1]) <= -accel_thr)
            if drop_ok:
                detected_falls_idx.append((int(end_win), int(start_win)))
            i += 1

        if return_scores:
            # Per-candidate SCORE = max over the backward window of (loss * effective weight).
            # By construction detect_falls(threshold=T)[0] == [det for det,score in <this> if score >= T]
            # (cross-checked in the LOFO cell). Mirrors the weighting below -- KEEP THE TWO IN SYNC.
            wtd = use_vel or use_accel_wt or use_clf_wt
            scored = []
            for det, det_start_win in detected_falls_idx:
                dws = max(0, det - (win_len - 1) - self.lower_bound)
                dwe = det - (win_len - 1)
                weight_az = 1.0
                if wtd and use_accel_wt:
                    az_min = min(centroidAz_history[det_start_win:det + 1])
                    if not np.isfinite(az_min):
                        az_min = 0.0
                    sev_az = min(1.0, max(0.0, -min(max(az_min, -g_clamp), 0.0) / g_clamp))
                    weight_az = 1 + scale_accel * sev_az
                Z_ref = centroidZ_history[det_start_win]
                # velocity drop-ratio: ONE value per candidate from the candidate's own predicted drop
                # (est at end_win=det, incl. the accel-extrapolation term if active), constant over the
                # backward window. KEEP IN SYNC with the main anomaly-filter block below.
                weight_vel = 1.0
                if wtd and use_vel and Z_ref > 0:
                    est = centroidZ_history[det] + centroidVz_history[det] * t
                    if use_accel_ex:
                        est += 0.5 * min(max(centroidAz_history[det], -g_clamp), g_clamp) * t ** 2
                    ratio = max(0, (Z_ref - est) / Z_ref)
                    weight_vel = 1 + weight_scale * (ratio ** weight_power)
                best = float('-inf')
                for j in range(dws, dwe + 1):
                    weight = 1.0
                    if wtd:
                        if Z_ref > 0:
                            if use_vel:
                                weight *= weight_vel
                            if use_accel_wt:
                                weight *= weight_az
                        if use_clf_wt:
                            weight *= 1 + scale_clf * clf_score_history[j]
                    wl = loss_history[j] * weight
                    if wl > best:
                        best = wl
                scored.append((det, best))
            return scored, len(detected_falls_idx)

        # Anomaly filtering. If any weight token is active the effective threshold is lowered by the
        # product of the active weight factors (velocity drop-ratio and/or accel severity); else a
        # plain binary anomaly check is used over the same backward window.
        weighted = use_vel or use_accel_wt or use_clf_wt
        final_detected_falls_idx    = []
        for det, det_start_win in detected_falls_idx:
            detection_window_early_buffer = self.lower_bound
            detection_window_start = max(0, det - (win_len - 1) - detection_window_early_buffer)
            detection_window_end = det - (win_len - 1)

            if weighted:
                Z_ref = centroidZ_history[det_start_win]
                # accel_weight: one severity value per detection -- min Az over [det_start_win, det],
                # clamped to free-fall and g-normalized to [0, 1].
                weight_az = 1.0
                if use_accel_wt:
                    az_min = min(centroidAz_history[det_start_win:det + 1])
                    if not np.isfinite(az_min):
                        az_min = 0.0
                    sev_az = min(1.0, max(0.0, -min(max(az_min, -g_clamp), 0.0) / g_clamp))
                    weight_az = 1 + scale_accel * sev_az
                # velocity drop-ratio: ONE value per candidate from the candidate's own predicted drop
                # (estimated_Z at end_win=det, incl. the accel-extrapolation term if active), constant over
                # the backward anomaly window -- matches candidate generation and effective_anomaly_thr.
                # KEEP IN SYNC with the return_scores block above.
                weight_vel = 1.0
                if use_vel and Z_ref > 0:
                    est = centroidZ_history[det] + centroidVz_history[det] * t
                    if use_accel_ex:
                        est += 0.5 * min(max(centroidAz_history[det], -g_clamp), g_clamp) * t ** 2
                    ratio = max(0, (Z_ref - est) / Z_ref)
                    weight_vel = 1 + weight_scale * (ratio ** weight_power)
                passed = False
                for j in range(detection_window_start, detection_window_end + 1):
                    weight = 1.0
                    if Z_ref > 0:
                        if use_vel:
                            weight *= weight_vel
                        if use_accel_wt:
                            weight *= weight_az
                    if use_clf_wt:
                        weight *= 1 + scale_clf * clf_score_history[j]
                    effective_threshold = threshold / weight
                    if loss_history[j] >= effective_threshold:
                        passed = True
                        break
                if passed:
                    final_detected_falls_idx.append(det)
            else:
                # Binary anomaly check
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

    def cal_roc_anomaly(self, loss_history, centroidZ_history, gt_start_falls, gt_predict_frames=None, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, centroidZ_thr=0.6, weight_scale=1.0, weight_power=1.0, accel_thr=None, g_clamp=9.8, scale_accel=0.0):
        n_gt_falls = len(gt_start_falls)
        tpr, fpr = [], []
        for threshold in np.arange(0.0, 10.0, 0.1):
            detected_falls_idx, _ = self.detect_falls(loss_history, centroidZ_history, threshold, centroidZ_thr, method=method, centroidVz_history=centroidVz_history, centroidAz_history=centroidAz_history, frame_duration=frame_duration, weight_scale=weight_scale, weight_power=weight_power, accel_thr=accel_thr, g_clamp=g_clamp, scale_accel=scale_accel)
            falls_tp, falls_fp, falls_fn = self.find_tpfpfn(detected_falls_idx, gt_start_falls, gt_predict_frames)
            tpr.append(len(falls_tp) / n_gt_falls)
            fpr.append(len(falls_fp))
        return tpr, fpr

    def cal_roc_centroid(self, loss_history, centroidZ_history, gt_start_falls, gt_predict_frames=None, method='drop', centroidVz_history=None, centroidAz_history=None, frame_duration=0.1, anomaly_thr=5, weight_scale=1.0, weight_power=1.0, accel_thr=None, g_clamp=9.8, scale_accel=0.0):
        n_gt_falls = len(gt_start_falls)
        tpr, fpr = [], []
        for centroid_thr in np.arange(0.0, 1.5, 0.02):
            detected_falls_idx, _ = self.detect_falls(loss_history, centroidZ_history, anomaly_thr, centroid_thr, method=method, centroidVz_history=centroidVz_history, centroidAz_history=centroidAz_history, frame_duration=frame_duration, weight_scale=weight_scale, weight_power=weight_power, accel_thr=accel_thr, g_clamp=g_clamp, scale_accel=scale_accel)

            falls_tp, falls_fp, falls_fn = self.find_tpfpfn(detected_falls_idx, gt_start_falls, gt_predict_frames)
            tpr.append(len(falls_tp) / n_gt_falls)
            fpr.append(len(falls_fp))

        return tpr, fpr

# ----------------------------------------------------------------------------

# Cell 5
# ===== SETUP: project_path + plotting/cluster helpers (plot_fall_window, cluster_detections, cluster_overlaps, local_maxima_top_n) =====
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
                     predicted_points=None,
                     accel_history=None,
                     accel_color="g", third_axis_label=None,
                     ylim_left=None,
                     ylim_right=None, ax=None, show=True):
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
        predicted_points: list of (frame, z_value, label) markers on centroidZ axis (generalizes predicted_point)
        accel_history: per-frame acceleration array, or dict {name:(arr,color)}; drawn on a third offset y-axis
        accel_color: color for the acceleration trace/axis (default "g")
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

    if ax is None:
        fig, ax1 = plt.subplots(figsize=(13, 4) if accel_history is not None else (12, 4))
    else:
        ax1 = ax
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Centroid Z (m)", color="k")
    ax1.plot(frames, centroidZ_history[plot_lo:plot_hi], "k-", linewidth=2, label="centroidZ")
    ax1.tick_params(axis="y", labelcolor="k")

    _pred_pts = list(predicted_points) if predicted_points else []
    if predicted_point is not None:
        _pred_pts = [predicted_point] + _pred_pts
    _pred_colors = ['purple', 'darkorange', 'teal', 'brown']
    for _pi, (pf, pz, plabel) in enumerate(_pred_pts):
        ax1.scatter([pf], [pz], marker='*', s=150,
                    color=_pred_colors[_pi % len(_pred_colors)], zorder=5, label=plabel)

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

    ax3 = None
    if accel_history is not None:
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("axes", 1.12))  # offset the third spine
        ax3.set_ylabel(third_axis_label if third_axis_label is not None else "Accel (m/s$^2$)", color=accel_color)
        if isinstance(accel_history, dict):
            for _nm, (_arr, _col) in accel_history.items():
                ax3.plot(frames, np.asarray(_arr)[plot_lo:plot_hi], color=_col,
                         linestyle="-", linewidth=1.3, alpha=0.8, label=_nm)
        else:
            ax3.plot(frames, np.asarray(accel_history)[plot_lo:plot_hi], color=accel_color,
                     linestyle="-", linewidth=1.3, alpha=0.8, label="centroidAz")
        ax3.tick_params(axis="y", labelcolor=accel_color)
        ax3.axhline(y=0.0, color=accel_color, linestyle=":", alpha=0.3)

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
    lines3, labels3 = (ax3.get_legend_handles_labels() if ax3 is not None else ([], []))
    ax1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, loc="upper left", fontsize="small")
    if ax is not None:
        _paneltitle = ' — '.join([_s for _s in (title, subtitle) if _s])
        if _paneltitle:
            ax1.set_title(_paneltitle, fontsize=9)
    elif title and subtitle:
        fig.suptitle(title, fontsize=13)
        ax1.set_title(subtitle, fontsize=10, color='gray')
    elif title:
        plt.title(title)
    if ax is None:
        plt.tight_layout()
    if save_path and ax is None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    if show:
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
# ===== SECTION: DS1 illustration (4 falls) — prereqs: SETUP imports/classes =====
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
# ===== SETUP: DS2 data, model inference & signals (shared by all sections) =====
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

# Acceleration signal (shared by all accel sections; quadratic_acceleration from the helpers cell).
centroidAz_history                      = quadratic_acceleration(centroidZ_history, win=10)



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

# Fall-region mask used by the causal evaluator (was created in cell 13; moved here so every
# section can use it). gt_falls_predict_idx is built in cell 9.
gt_predict_frames = set(int(x) for x in gt_falls_predict_idx)

# ----------------------------------------------------------------------------

# Cell 11
# ===== SECTION: base post-hoc ROC (compute_metric, 3 models) — prereqs: SETUP (cells 1-10) =====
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
# ===== SECTION: early-predict ROC sweeps (3 models) — prereqs: SETUP (cells 1-10) =====
# Early prediction evaluation on DS2 (gt_predict_frames comes from SETUP / cell 10).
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
            method_arg = 'velocity_weight'
            vz_arg = centroidVz_history

        tpr, fpr = calculator.cal_roc_centroid(
            HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
            method=method_arg, centroidVz_history=vz_arg, weight_scale=0.0,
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
            method='velocity_weight', centroidVz_history=centroidVz_history,
            anomaly_thr=anom_thr,
            weight_scale=(scale if weighted else 0.0), weight_power=power,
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
                method_arg = 'velocity_weight'
                vz_arg = centroidVz_history

            tpr, fpr = calculator.cal_roc_anomaly(
                HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
                method=method_arg, centroidVz_history=vz_arg, weight_scale=0.0,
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
    ('Vz-projection p=1,s=1.5',       'velocity_weight', False, 1.0, 1.0, 'y'),
    ('Vz-projection w p=1.5,s=3',     'velocity_weight', True,  3,   1.5, 'r'),
    ('Vz-projection w p=1,s=3.0',     'velocity_weight', True,  3.0, 1.0, 'b'),
    ('Vz-projection w p=2,s=2.0',     'velocity_weight', True,  2.0, 2.0, 'c'),
    ('Vz-projection w p=1,s=3.5',     'velocity_weight', True,  3.5, 1.0, 'g'),
    ('Vz-projection w p=2,s=1.5',     'velocity_weight', True,  1.5, 2.0, 'm'),
]

for gap in [1, 2, 3]:
    calculator = compute_metric_early_predict(prediction_gap=gap)
    for cz_thr in [0.2, 0.4, 0.6, 0.8]:
        plt.figure(figsize=(10, 6))

        for cfg_name, method_arg, weighted, scale, power, color in weighted_configs:
            vz_arg = centroidVz_history if method_arg == 'velocity_weight' else None
            tpr, fpr = calculator.cal_roc_anomaly(
                HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
                method=method_arg, centroidVz_history=vz_arg,
                centroidZ_thr=cz_thr,
                weight_scale=(scale if weighted else 0.0), weight_power=power,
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
    ('MVP-Algorithm p=2,s=1.5,cz=0.6',  'velocity_weight', True,  1.5, 2.0, 0.6, 'm'),
    ('MVP-Algorithm p=1,s=3.5,cz=0.6',  'velocity_weight', True,  3.5, 1.0, 0.6, 'g'),
    ('MVP-Algorithm p=1.5,s=4,cz=0.6',  'velocity_weight', True,  4.0, 1.5, 0.6, 'c'),
    ('MVP-Algorithm p=0,s=0,cz=0.6',  'velocity_weight',       True, 0.0, 0.0, 0.6, 'b'),
    ('Basic-Algorithm cZ=0.6',       'drop',     False, 1.0, 1.0, 0.6, 'k'),
    ('Basic-Algorithm cZ=0.4',       'drop',     False, 1.0, 1.0, 0.4, 'r'),
]

combined_configs_08 = [
    ('MVP-Algorithm p=2,s=1.5,cz=0.8',  'velocity_weight', True,  1.5, 2.0, 0.8, 'm'),
    ('MVP-Algorithm p=1,s=3.5,cz=0.8',  'velocity_weight', True,  3.5, 1.0, 0.8, 'g'),
    ('MVP-Algorithm p=1.5,s=4,cz=0.8',  'velocity_weight', True,  4.0, 1.5, 0.8, 'c'),
    ('MVP-Algorithm p=0,s=0,cz=0.8',  'velocity_weight', True,  0.0, 0.0, 0.8, 'b'),
    ('Basic-Algorithm cZ=0.6',       'drop',     False, 1.0, 1.0, 0.6, 'k'),
    ('Basic-Algorithm cZ=0.4',       'drop',     False, 1.0, 1.0, 0.4, 'r'),
]
combined_configs_list = [combined_configs_06, combined_configs_08]


for cfg_set in combined_configs_list:
  for gap in [2]:
      calculator = compute_metric_early_predict(prediction_gap=gap)
      plt.figure(figsize=(10, 6))

      for cfg_name, method_arg, weighted, scale, power, cz_thr, color in cfg_set:
          vz_arg = centroidVz_history if method_arg == 'velocity_weight' else None
          tpr, fpr = calculator.cal_roc_anomaly(
              HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
              method=method_arg, centroidVz_history=vz_arg,
              centroidZ_thr=cz_thr,
              weight_scale=(scale if weighted else 0.0), weight_power=power,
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
    vz_arg = centroidVz_history if method_arg == 'velocity_weight' else None
    tpr, fpr = calculator.cal_roc_anomaly(
        HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
        method=method_arg, centroidVz_history=vz_arg,
        centroidZ_thr=cz_thr,
        weight_scale=(scale if weighted else 0.0), weight_power=power,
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
# ===== SECTION: milestone-3 demo (fall classifier + first-detection) — prereqs: SETUP (cells 1-10) =====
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
        centroidZ_thr=0.6, method='velocity_weight',
        centroidVz_history=centroidVz_history,
        weight_scale=3.5, weight_power=1.0,
    )
    vu_dets, _ = calc_tmp.detect_falls(
        HVRAE_loss_history, centroidZ_history, thr,
        centroidZ_thr=0.6, method='velocity_weight',
        centroidVz_history=centroidVz_history,
        weight_scale=0.0,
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
    centroidZ_thr=0.6, method='velocity_weight',
    centroidVz_history=centroidVz_history,
    weight_scale=3.5, weight_power=1.0,
)
vel_unw_dets, _ = calc.detect_falls(
    HVRAE_loss_history, centroidZ_history, anomaly_thr,
    centroidZ_thr=0.6, method='velocity_weight',
    centroidVz_history=centroidVz_history,
    weight_scale=0.0,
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
    centroidZ_thr=0.6, method='velocity_weight',
    centroidVz_history=centroidVz_history,
    weight_scale=3.5, weight_power=1.0,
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
            method='velocity_weight', centroidVz_history=centroidVz_history,
            centroidZ_thr=0.4, weight_scale=0.0,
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
# ===== SECTION (§10b): velocity prediction quality — prereqs: SETUP (cells 1-10) =====
# Quantifies how well the detector's height extrapolation forecasts the gap-ahead centroidZ.
# Predictor under test == the velocity_weight candidate (detect_falls: Z[i] + Vz[i]*t, t=gap*0.1),
# plus the accel_extrapolation 2nd-order term (0.5*clip(Az,+-g_clamp)*t**2). Pure kinematics — no
# HVRAE / loss involved. Reports MAE/RMSE/bias and a SKILL score vs a persistence ("height stays
# put") baseline, stratified by region. skill>0 => the forecast beats persistence.
GAPS          = [2, 3]
FRAME_DUR     = 0.1        # s/frame, matches detect_falls frame_duration
G_CLAMP       = 9.8        # Az clip, matches detect_falls g_clamp
PRE_DROP      = 12         # frames before hit-ground counted as "fall descent" (~1 s drop)
POST_GROUND   = 3          # frames after hit-ground still part of the descent region

_cZ  = np.asarray(centroidZ_history, dtype=float)
_vzR = np.asarray(centroidVz_history, dtype=float)                       # radar-reported (what the detector uses)
_vzN = np.asarray(numerical_velocity(centroidZ_history), dtype=float)    # finite-difference (cf. §9/§10)
_Az  = np.asarray(centroidAz_history, dtype=float)                       # quadratic_acceleration (SETUP, win=10)
_N   = len(_cZ)

# "fall descent" = union of [hit-PRE_DROP, hit+POST_GROUND] over gt_start_falls (mask on the from-frame i,
# i.e. the detector's decision frame). Swap for gt_falls_predict_idx (DS2_PREDICT) for a height-based region.
_fall_mask = np.zeros(_N, dtype=bool)
for _hit in np.asarray(gt_start_falls, dtype=int):
    _fall_mask[max(0, _hit - PRE_DROP): min(_N, _hit + POST_GROUND + 1)] = True
_REGIONS = [('all frames', np.ones(_N, dtype=bool)),
            ('fall descent', _fall_mask),
            ('normal', ~_fall_mask)]

def _err_stats(pred, actual):
    e = pred - actual
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))

_hdr = f"{'gap':>3}  {'predictor':>14}  {'region':>13}  {'n':>5}  {'MAE':>6}  {'RMSE':>6}  {'bias':>7}  {'skill':>7}"
print(_hdr)
print('-' * len(_hdr))
for _gap in GAPS:
    _t   = _gap * FRAME_DUR
    _idx = np.arange(0, _N - _gap)            # valid from-frames: i+gap stays in range
    _actual  = _cZ[_idx + _gap]               # true gap-ahead height
    _persist = _cZ[_idx]                       # persistence baseline ("height stays put")
    _preds = {
        'radar Vz':       _cZ[_idx] + _vzR[_idx] * _t,
        'numerical Vz':   _cZ[_idx] + _vzN[_idx] * _t,
        'radar Vz+accel': _cZ[_idx] + _vzR[_idx] * _t
                          + 0.5 * np.clip(_Az[_idx], -G_CLAMP, G_CLAMP) * _t ** 2,
    }
    for _pname, _pred in _preds.items():
        for _rname, _reg in _REGIONS:
            _m = _reg[_idx] & np.isfinite(_pred) & np.isfinite(_actual)
            if _m.sum() == 0:
                continue
            _mae, _rmse, _bias = _err_stats(_pred[_m], _actual[_m])
            _mse_pred = float(np.mean((_pred[_m]    - _actual[_m]) ** 2))
            _mse_per  = float(np.mean((_persist[_m] - _actual[_m]) ** 2))
            _skill    = (1 - _mse_pred / _mse_per) if _mse_per > 1e-12 else float('nan')
            print(f"{_gap:>3}  {_pname:>14}  {_rname:>13}  {int(_m.sum()):>5}  "
                  f"{_mae:>6.3f}  {_rmse:>6.3f}  {_bias:>+7.3f}  {_skill:>+7.3f}")
    print()

print("skill = 1 - MSE_forecast / MSE_persistence  (persistence = 'height stays put', Z_hat = Z[i]).")
print("skill > 0 in 'fall descent' => velocity (and/or accel) extrapolation genuinely forecasts the drop;")
print("skill <= 0 in 'normal' is expected (Vz is noise when stationary) and is why the detector gates on a drop.")

# ----------------------------------------------------------------------------

# Cell 26
# ===== SECTION: signal overview plots — prereqs: SETUP (cells 1-10) =====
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

# Cell 27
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

# Cell 28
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

# Cell 29
# ===== SECTION: HVRAE vs HVRAE_SL debug — prereqs: SETUP (cells 1-10) =====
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

# Cell 30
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

# Cell 31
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

# Cell 32
# ===== SETUP: comparison toolkit (run after the data setup; required by every comparison section) =====
# Defines the F-score comparison toolkit + the lazily-filled TOP_CONFIGS_BY_GAP cache and
# ensure_selected(method, gap), which selects+caches a method's top configs on demand. Because of
# that cache, each comparison SECTION below is self-contained: it only needs this cell + the data
# setup (cells 1-10), never another section.
GAPS = [2, 3, 4]
win_len = 10

# Config-search grids (modest, tunable)
F_ANOMALY_GRID = [0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]   # floor 0.2 (matches original baseline), fine low end where the optimum lives, coarse tail. (The 0.5 floor was a regression.)
F_CZ_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]
F_SCALE_GRID = [0.0, 0.5, 1.0, 2.0, 3.5]
F_POWER_GRID = [1.0, 1.5, 2.0]
F_ACCEL_GRID = [None, 1.5, 1.8, 2.0]
# Fine grids: velocity_weight's (scale, power) and accel_weight's scale_accel; clf_weight's scale_clf.
F_SCALE_GRID_FINE = [0.0, 0.5, 1.0, 2.0, 3.5]   # coarsened; scale_accel/scale_clf use this grid too
F_POWER_GRID_FINE = [1.0, 1.5, 2.0]   # coarsened


def fbeta(tp, fp, fn, beta):
    """F-beta from counts: precision = TP/(TP+FP), recall = TP/(TP+FN)."""
    if tp == 0 or (tp + fp) == 0:
        return 0.0
    P = tp / (tp + fp)
    R = tp / (tp + fn)
    if P == 0 and R == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * P * R / (b2 * P + R)


def lead_time_for_fall(dets, F, calc):
    """Earliness of a detection for the fall whose hit-ground PATTERN index is F.
    Window = [F - calc.lower_bound, F - calc.prediction_gap] -- the SAME causal pre-impact TP
    window find_tpfpfn uses (read from `calc`, never hardcoded). Returns (in_window, lead):
    lead = F - earliest in-window detection (patterns before impact; larger = earlier). Whether the
    fall is actually a TP is decided by find_tpfpfn's greedy match; this only computes the lead."""
    lo, hi = F - calc.lower_bound, F - calc.prediction_gap
    din = [d for d in dets if lo <= d <= hi]
    if not din:
        return (False, float('nan'))
    return (True, F - min(din))


def run_config(loss_history, cfg, az_history=None):
    """detect_falls + find_tpfpfn for a fully-specified token config. Returns (dets, tp, fp, fn).
    az_history overrides the acceleration source for accel tokens (default: global centroidAz_history)."""
    m = cfg['method']
    toks = parse_method(m)
    kwargs = dict(method=m, centroidZ_thr=cfg['centroidZ_thr'])
    if 'velocity_weight' in toks:
        kwargs.update(centroidVz_history=centroidVz_history,
                      weight_scale=cfg['scale'], weight_power=cfg['power'])
    if toks & {'accel_extrapolation', 'accel_gate', 'accel_weight'}:
        kwargs['centroidAz_history'] = az_history if az_history is not None else centroidAz_history
    if 'accel_gate' in toks:
        kwargs['accel_thr'] = cfg['accel_thr']
    if 'accel_weight' in toks:
        kwargs.update(scale_accel=cfg['scale_accel'])
    if 'clf_weight' in toks:
        kwargs.update(clf_score_history=clf_score_history, scale_clf=cfg['scale_clf'])
    dets, _ = calc.detect_falls(loss_history, centroidZ_history, cfg['anomaly_thr'], **kwargs)
    tp, fp, fn = calc.find_tpfpfn(dets, gt_start_falls, gt_predict_frames)
    return dets, tp, fp, fn


def _config_grid(method, vel_scale=None, vel_power=None):
    """Build the sweep grid for a token method. velocity_weight sweeps (scale, power) -- on the FINE
    grid unless an accel candidate term is present; accel_gate sweeps accel_thr (incl. None=off);
    accel_weight sweeps scale_accel (clf_weight sweeps scale_clf) on the fine grid with the velocity factor PINNED to
    (vel_scale, vel_power)."""
    m = canonical_method(method)
    toks = parse_method(m)
    has_vw, has_ae = 'velocity_weight' in toks, 'accel_extrapolation' in toks
    has_ag, has_aw = 'accel_gate' in toks, 'accel_weight' in toks
    has_clf = 'clf_weight' in toks
    fine = has_vw and not (has_ae or has_ag)
    sgrid = F_SCALE_GRID_FINE if fine else F_SCALE_GRID
    pgrid = F_POWER_GRID_FINE if fine else F_POWER_GRID
    grid = []
    for a in F_ANOMALY_GRID:
        for cz in F_CZ_GRID:
            base = {'method': m, 'anomaly_thr': float(a), 'centroidZ_thr': float(cz)}
            # velocity factor: pinned when accel_weight is present (the accel factor is the sweep),
            # otherwise swept; absent when there is no velocity_weight token.
            if has_vw and (has_aw or has_clf):
                vel_pairs = [(vel_scale, vel_power)]
            elif has_vw:
                vel_pairs = [(s, p) for s in sgrid for p in pgrid]
            else:
                vel_pairs = [(None, None)]
            for (s, p) in vel_pairs:
                for at in (F_ACCEL_GRID if has_ag else [None]):
                    for azs in (F_SCALE_GRID_FINE if has_aw else [None]):
                        for clfs in (F_SCALE_GRID_FINE if has_clf else [None]):
                            cfg = dict(base)
                            if has_vw:
                                cfg['scale'], cfg['power'] = s, p
                            if has_ag:
                                cfg['accel_thr'] = at
                            if has_aw:
                                cfg['scale_accel'] = azs
                            if has_clf:
                                cfg['scale_clf'] = clfs
                            grid.append(cfg)
    return grid


def select_top_configs(method, loss_history, az_history=None, k=3, vel_scale=None, vel_power=None):
    """Sweep a method's grid; return {'F1': [top-k], 'F2': [top-k]} (each cfg carries tp/fp/fn/F1/F2).
    Tie-break prefers the smaller anomaly_thr."""
    scored = []
    for cfg in _config_grid(method, vel_scale=vel_scale, vel_power=vel_power):
        _, tp, fp, fn = run_config(loss_history, cfg, az_history=az_history)
        ntp, nfp, nfn = len(tp), len(fp), len(fn)
        scored.append(dict(cfg, tp=ntp, fp=nfp, fn=nfn,
                           F1=fbeta(ntp, nfp, nfn, 1.0), F2=fbeta(ntp, nfp, nfn, 2.0)))
    return {fk: sorted(scored, key=lambda c: (c[fk], -c['anomaly_thr']), reverse=True)[:k]
            for fk in ('F1', 'F2')}


def cfg_label(cfg):
    """Short label (see legend). e.g. a=0.20,cz=0.50,s=1.0,p=1.0,at=2.0"""
    toks = parse_method(cfg['method'])
    s = f"a={cfg['anomaly_thr']:.2f},cz={cfg['centroidZ_thr']:.2f}"
    if 'velocity_weight' in toks:
        s += f",s={cfg['scale']},p={cfg['power']}"
    if 'accel_gate' in toks:
        s += f",at={cfg['accel_thr']}"
    if 'accel_weight' in toks:
        s += f",azs={cfg['scale_accel']}"
    if 'clf_weight' in toks:
        s += f",clfs={cfg['scale_clf']}"
    return s


def cfg_full_label(cfg):
    """Full-name label for the print-before-plot blocks."""
    toks = parse_method(cfg['method'])
    parts = [f"method={cfg['method']}", f"anomaly_thr={cfg['anomaly_thr']:.2f}",
             f"centroidZ_thr={cfg['centroidZ_thr']:.2f}"]
    if 'velocity_weight' in toks:
        parts += [f"scale={cfg['scale']}", f"power={cfg['power']}"]
    if 'accel_gate' in toks:
        parts += [f"accel_thr={cfg['accel_thr']}"]
    if 'accel_weight' in toks:
        parts += [f"scale_accel={cfg['scale_accel']}"]
    if 'clf_weight' in toks:
        parts += [f"scale_clf={cfg['scale_clf']}"]
    return ", ".join(parts)


def effective_anomaly_thr(cfg, end_win, az_history=None):
    """Effective (weighted) anomaly threshold at the decision window ending at end_win. No weight
    token -> base anomaly_thr. Mirrors detect_falls weighting. Illustration only; detector unchanged."""
    toks = parse_method(cfg['method'])
    base = cfg['anomaly_thr']
    has_vw, has_aw = 'velocity_weight' in toks, 'accel_weight' in toks
    has_clf = 'clf_weight' in toks
    if not (has_vw or has_aw or has_clf):
        return base
    start_win = end_win - (win_len - 1)
    if start_win < 0:
        return base
    Z_ref = centroidZ_history[start_win]
    if Z_ref <= 0:
        return base
    t = prediction_gap * 0.1
    weight = 1.0
    if has_vw:
        est = centroidZ_history[end_win] + centroidVz_history[end_win] * t
        if 'accel_extrapolation' in toks:
            az = (az_history if az_history is not None else centroidAz_history)[end_win]
            est += 0.5 * min(max(az, -9.8), 9.8) * t ** 2
        ratio = max(0.0, (Z_ref - est) / Z_ref)
        weight *= 1 + cfg['scale'] * (ratio ** cfg['power'])
    if has_aw:
        azh = az_history if az_history is not None else centroidAz_history
        az_min = min(azh[max(0, start_win):end_win + 1])
        if not np.isfinite(az_min):
            az_min = 0.0
        sev_az = min(1.0, max(0.0, -min(max(az_min, -9.8), 0.0) / 9.8))
        weight *= 1 + cfg['scale_accel'] * sev_az
    if has_clf:
        weight *= 1 + cfg['scale_clf'] * clf_score_history[end_win]
    return base / weight


def predicted_height(cfg, end_win, az_history=None):
    """Predicted centroidZ prediction_gap frames ahead = the candidate's estimated_Z
    (velocity_weight adds Vz*t, accel_extrapolation adds 0.5*Az*t**2). Returns (frame, Z), or
    None when no extrapolation term applies (e.g. bare drop)."""
    toks = parse_method(cfg['method'])
    has_vw, has_ae = 'velocity_weight' in toks, 'accel_extrapolation' in toks
    if not (has_vw or has_ae):
        return None
    t = prediction_gap * 0.1
    est = centroidZ_history[end_win]
    if has_vw:
        est += centroidVz_history[end_win] * t
    if has_ae:
        az = (az_history if az_history is not None else centroidAz_history)[end_win]
        est += 0.5 * min(max(az, -9.8), 9.8) * t ** 2
    return (end_win + prediction_gap, est)


def plot_compare_fall(center_frame, end_win, specs, fk, gt_label, title, save_path=None):
    """One per-fall plot. specs = [{label, cfg, color, az}]. Draws each method's base (drop) or
    effective (velocity/accel) anomaly threshold, predicted height (weighted methods), the pattern
    window start/end vlines, and an acceleration overlay (each accel spec's az)."""
    start_win = max(0, end_win - (win_len - 1))
    thr_lines, pred_pts, accel_traces = [], [], {}
    for sp in specs:
        cfg, color, az = sp['cfg'], sp['color'], sp.get('az')
        toks = parse_method(cfg['method'])
        if not (toks & {'velocity_weight', 'accel_weight', 'clf_weight'}):
            thr_lines.append((cfg['anomaly_thr'], color, f"{sp['label']} base_thr={cfg['anomaly_thr']:.2f}"))
        else:
            eff = effective_anomaly_thr(cfg, end_win, az)
            thr_lines.append((eff, color, f"{sp['label']} eff_thr={eff:.2f}"))
        ph = predicted_height(cfg, end_win, az)
        if ph is not None:
            pred_pts.append((ph[0], ph[1], f"{sp['label']} predicted Z={ph[1]:.2f}m"))
        if toks & {'accel_extrapolation', 'accel_gate', 'accel_weight'}:
            accel_traces[f"{sp['label']} Az"] = ((az if az is not None else centroidAz_history), color)
    win_lines = [(start_win, "gray", "win start"), (end_win, "dimgray", "win end")]
    plot_fall_window(gt_frame=center_frame, centroidZ_history=centroidZ_history,
                     loss_histories={"HVRAE": (HVRAE_loss_history, "r")},
                     accel_history=(accel_traces or None),
                     gt_label=gt_label, threshold_line=thr_lines,
                     predicted_points=(pred_pts or None),
                     labeled_detections=win_lines, title=title, save_path=save_path)


def compare_pair(labelA, topA, azA, labelB, topB, azB):
    """Top-1 x top-1 per F-metric. Returns results[fk] with detections/tp/fp/fn and disagreement
    sets A_only (A catches, B misses) / B_only (B catches, A misses)."""
    results = {}
    for fk in ('F1', 'F2'):
        cfgA, cfgB = topA[fk][0], topB[fk][0]
        a_dets, a_tp, a_fp, a_fn = run_config(HVRAE_loss_history, cfgA, az_history=azA)
        b_dets, b_tp, b_fp, b_fn = run_config(HVRAE_loss_history, cfgB, az_history=azB)
        a_tp_f = set(int(gt_start_falls[t]) for t in a_tp); a_fn_f = set(int(x) for x in a_fn)
        b_tp_f = set(int(gt_start_falls[t]) for t in b_tp); b_fn_f = set(int(x) for x in b_fn)
        results[fk] = dict(cfgA=cfgA, cfgB=cfgB, a_dets=a_dets, a_tp=a_tp, a_fp=a_fp, a_fn=a_fn,
                           b_dets=b_dets, b_tp=b_tp, b_fp=b_fp, b_fn=b_fn,
                           A_only=sorted(a_tp_f & b_fn_f), B_only=sorted(b_tp_f & a_fn_f))
    return results


def report_tpfn(results, labelA, azA, colorA, labelB, azB, colorB):
    """#8: print F1 then F2 TP/FN summaries (no plots), then render all plots (each preceded by
    the used configs + caught/missed context)."""
    for fk in ('F1', 'F2'):
        r = results[fk]
        print(f"\n[{fk}] {labelA} (top1) vs {labelB} (top1)")
        print(f"   {labelA}: {cfg_full_label(r['cfgA'])}  ->  TP={len(r['a_tp'])} FP={len(r['a_fp'])} FN={len(r['a_fn'])}")
        print(f"   {labelB}: {cfg_full_label(r['cfgB'])}  ->  TP={len(r['b_tp'])} FP={len(r['b_fp'])} FN={len(r['b_fn'])}")
        print(f"   caught by {labelA} only (missed by {labelB}): {len(r['A_only'])} -> {r['A_only']}")
        print(f"   caught by {labelB} only (missed by {labelA}): {len(r['B_only'])} -> {r['B_only']}")
    for fk in ('F1', 'F2'):
        r = results[fk]
        specs = [dict(label=labelA, cfg=r['cfgA'], color=colorA, az=azA),
                 dict(label=labelB, cfg=r['cfgB'], color=colorB, az=azB)]
        for frames, caught, missed in [(r['A_only'], labelA, labelB), (r['B_only'], labelB, labelA)]:
            for gt_first in frames:
                end_win = int(gt_first) - prediction_gap
                print(f"\n[{fk}] GT fall {gt_first}: CAUGHT by {caught}, MISSED by {missed}")
                print(f"   {labelA}: {cfg_full_label(r['cfgA'])}")
                print(f"   {labelB}: {cfg_full_label(r['cfgB'])}")
                plot_compare_fall(int(gt_first), end_win, specs, fk, gt_label="gt_start_fall",
                                  title=f"[{fk}] GT fall {gt_first}: caught by {caught}, missed by {missed}")


def report_fp(results, labelA, azA, colorA, labelB, azB, colorB):
    """#8: print F1 then F2 FP-disagreement summaries (no plots), then render all FP plots."""
    for fk in ('F1', 'F2'):
        r = results[fk]
        a_cl = cluster_detections(r['a_dets']); a_fpc = [a_cl[x] for x in r['a_fp']]
        b_cl = cluster_detections(r['b_dets']); b_fpc = [b_cl[x] for x in r['b_fp']]
        r['_a_only_fp'] = [c for c in a_fpc if not cluster_overlaps(c, b_fpc)]
        r['_b_only_fp'] = [c for c in b_fpc if not cluster_overlaps(c, a_fpc)]
        print(f"\n[{fk}] FP clusters — {labelA}: {len(a_fpc)}, {labelB}: {len(b_fpc)}; "
              f"{labelA}-only: {len(r['_a_only_fp'])}, {labelB}-only: {len(r['_b_only_fp'])}")
    for fk in ('F1', 'F2'):
        r = results[fk]
        specs = [dict(label=labelA, cfg=r['cfgA'], color=colorA, az=azA),
                 dict(label=labelB, cfg=r['cfgB'], color=colorB, az=azB)]
        for who, clusters in [(labelA, r['_a_only_fp']), (labelB, r['_b_only_fp'])]:
            for ci, cluster in enumerate(clusters):
                rep = int(cluster[0])
                print(f"\n[{fk}] {who}-only FP cluster {ci} @ {cluster}; centroidZ={centroidZ_history[rep]:.3f}")
                print(f"   {labelA}: {cfg_full_label(r['cfgA'])}")
                print(f"   {labelB}: {cfg_full_label(r['cfgB'])}")
                plot_compare_fall(rep, rep, specs, fk, gt_label="first det",
                                  title=f"[{fk}] {who}-only FP cluster {ci} (frame {rep})")


def print_top3(method, top_configs=None):
    tc = (top_configs if top_configs is not None else TOP_CONFIGS[method])
    for fk in ('F1', 'F2'):
        print(f"\nTop-3 {method} configs by {fk}:")
        for rank, c in enumerate(tc[fk]):
            print(f"  #{rank+1}: {cfg_label(c):52s} TP={c['tp']:2d} FP={c['fp']:2d} FN={c['fn']:2d}  "
                  f"F1={c['F1']:.3f} F2={c['F2']:.3f}")


TOP_CONFIGS_BY_GAP = {}      # gap -> {method -> {'F1':[...], 'F2':[...]}}; filled lazily by ensure_selected


def ensure_selected(method, gap):
    """Select + cache TOP_CONFIGS_BY_GAP[gap][canonical method] (top-3 by F1 and F2) on demand, and
    set the global calc/prediction_gap to `gap`. For any method containing accel_weight the velocity
    factor is fixed to velocity_weight's per-F-metric best (selected first). Lets each comparison
    section run standalone after SETUP; a repeated method is computed once and reused."""
    global calc, prediction_gap
    prediction_gap = gap
    calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
    mkey = canonical_method(method)
    toks = parse_method(mkey)
    g = TOP_CONFIGS_BY_GAP.setdefault(gap, {})
    if mkey in g:
        return g[mkey]
    if toks & {'accel_weight', 'clf_weight'}:
        velo = ensure_selected('velocity_weight', gap)
        prediction_gap = gap
        calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
        az = centroidAz_history if (toks & {'accel_extrapolation', 'accel_gate', 'accel_weight'}) else None
        awt = {}
        for fk in ('F1', 'F2'):
            vb = velo[fk][0]
            sel = select_top_configs(mkey, HVRAE_loss_history, az_history=az,
                                     vel_scale=vb['scale'], vel_power=vb['power'])
            awt[fk] = sel[fk]
        g[mkey] = awt
    else:
        az = centroidAz_history if (toks & {'accel_extrapolation', 'accel_gate'}) else None
        g[mkey] = select_top_configs(mkey, HVRAE_loss_history, az_history=az)
    return g[mkey]


# ---- Legend (printed once) ----
print("=" * 78)
print("LEGEND  config fields:  a=anomaly_thr  cz=centroidZ_thr  s/p=velocity_weight scale/power  at=accel_gate thr  azs=accel_weight scale  clfs=clf_weight scale")
print("        metrics:        TP=falls caught   FP=false-alarm clusters   FN=falls missed")
print("        F1/F2:          F-beta (precision=TP/(TP+FP), recall=TP/(TP+FN); F2 weights recall)")
print("        comparison:     each method's top-1 config (by F1, then by F2) is compared head-to-head")
print("=" * 78)

# ----------------------------------------------------------------------------

# Cell 33
# =====================================================================================
# P0 DIAGNOSTIC -- does per-point DOPPLER DISPERSION rise BEFORE the body hits the ground,
# and does it separate fall-onset from VIGOROUS normal motion?
#
# This is the make-or-break check for the whole Doppler early-prediction thesis. It is
# PURELY DIAGNOSTIC: it trains nothing and detects nothing. It uses only padding-immune
# 2nd-moment features (per-frame VARIANCE / STD of Doppler); proposed_oversampling preserves
# per-frame variance (see its asserts), so std computed on the cached (N,10,64,4) tensor
# equals the real-cloud std -- NO change to load_bin is required.
#
# Index convention: everything is indexed like centroidZ_history / loss_history (index i ==
# frame i). A future method='score' detector firing at index i is a TRUE POSITIVE for fall k
# iff  i in [F_k - lower_bound, F_k - prediction_gap], i.e. BEFORE impact frame F_k. So we
# test whether the dispersion feature is elevated on exactly those pre-impact indices,
# relative to (vigorous) normal motion, while centroidZ is still high.
# =====================================================================================

# --- parameters (match the milestone-3 / accel cells: gap=2, lower_bound=5) ---
p0_LOWER_BOUND    = 5
p0_PREDICTION_GAP = 2
p0_EVENT_WIN      = 25     # frames each side of impact for the trajectory plots
p0_NORMAL_GUARD   = 25     # a "normal" index must be at least this far from any impact frame
p0_VIG_PCTILE     = 66     # "vigorous normal" = normals above this percentile of bulk motion
p0_QUIET_PCTILE   = 34     # "quiet normal"    = normals below this percentile of bulk motion
p0_DOP            = 3      # Doppler channel index in (delta_x, delta_y, z, Doppler)
p0_SHOW_PER_FALL  = True   # render the per-fall trajectory grid (first p0_MAX_GRID falls)
p0_MAX_GRID       = 9

p0_data = np.array(inferencedata)                      # (N, 10, 64, 4)
p0_N    = p0_data.shape[0]
p0_cz   = np.asarray(centroidZ_history, dtype=float)   # height per index
p0_F    = np.asarray(sorted(int(f) for f in gt_start_falls), dtype=int)  # impact frames
p0_ong  = set(int(x) for x in gt_predict_frames)       # on-ground mask

# --- padding-immune Doppler dispersion features (index-aligned to centroidZ_history) ---
# per-frame std of Doppler over the 64 points (variance preserved by the oversampler).
# p0_disp  = dispersion magnitude (mean over the pattern's 10 frames)
# p0_slope = onset rate (OLS slope of per-frame std across the 10 frames) -- the EARLY signal
p0_perframe_std = p0_data[:, :, :, p0_DOP].std(axis=2)              # (N, 10)
p0_disp         = p0_perframe_std.mean(axis=1)                      # (N,)
p0_tc           = np.arange(p0_perframe_std.shape[1]) - (p0_perframe_std.shape[1] - 1) / 2.0
p0_slope        = (p0_perframe_std * p0_tc).sum(axis=1) / (p0_tc ** 2).sum()
p0_bulk         = np.abs(p0_data[:, :, :, p0_DOP]).mean(axis=(1, 2))   # bulk-motion proxy

# --- group index sets (all in the centroidZ_history index space) ---
p0_pre = sorted({i for f in p0_F
                 for i in range(int(f) - p0_LOWER_BOUND, int(f) - p0_PREDICTION_GAP + 1)
                 if 0 <= i < p0_N})
p0_near = np.zeros(p0_N, dtype=bool)
for f in p0_F:
    p0_near[max(0, int(f) - p0_NORMAL_GUARD): min(p0_N, int(f) + p0_NORMAL_GUARD + 1)] = True
p0_norm = np.array([i for i in range(p0_N) if not p0_near[i] and i not in p0_ong], dtype=int)
p0_pre  = np.array(p0_pre, dtype=int)
p0_ongi = np.array(sorted(i for i in p0_ong if 0 <= i < p0_N), dtype=int)
p0_cut  = np.percentile(p0_bulk[p0_norm], p0_VIG_PCTILE)
p0_vig  = p0_norm[p0_bulk[p0_norm] >= p0_cut]
p0_cut_lo = np.percentile(p0_bulk[p0_norm], p0_QUIET_PCTILE)
p0_quiet  = p0_norm[p0_bulk[p0_norm] <= p0_cut_lo]   # bottom-tail hard negative (disjoint from p0_vig)

# --- rank-based AUC (Mann-Whitney), pure numpy with tie averaging ---
def p0_avg_ranks(v):
    v = np.asarray(v, float); order = np.argsort(v, kind='mergesort'); sv = v[order]
    raw = np.arange(1, len(v) + 1, dtype=float); avg = raw.copy(); s = 0
    for k in range(1, len(v) + 1):
        if k == len(v) or sv[k] != sv[s]:
            avg[s:k] = raw[s:k].mean(); s = k
    r = np.empty(len(v), float); r[order] = avg; return r

def p0_auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    r = p0_avg_ranks(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))

def p0_cohen_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else float('nan')

# --- headline numbers ---
print("=" * 80)
print("P0 DIAGNOSTIC  |  Doppler dispersion as an EARLY (pre-impact) fall signal")
print("=" * 80)
print(f"falls={len(p0_F)}  pre-impact idx={len(p0_pre)}  on-ground idx={len(p0_ongi)}  "
      f"normal idx={len(p0_norm)}  vigorous-normal idx={len(p0_vig)}  quiet-normal idx={len(p0_quiet)}")
print(f"pre-impact window = [F-{p0_LOWER_BOUND}, F-{p0_PREDICTION_GAP}]  "
      f"(lead-time {p0_PREDICTION_GAP}..{p0_LOWER_BOUND} frames before impact)")
print("-" * 80)
for p0_name, p0_feat in [("disp (magnitude)", p0_disp), ("disp_slope (onset rate)", p0_slope)]:
    p0_a_vig   = p0_auc(p0_feat[p0_pre], p0_feat[p0_vig])
    p0_a_quiet = p0_auc(p0_feat[p0_pre], p0_feat[p0_quiet])
    p0_a_all   = p0_auc(p0_feat[p0_pre], p0_feat[p0_norm])
    p0_d_vig   = p0_cohen_d(p0_feat[p0_pre], p0_feat[p0_vig])
    print(f"{p0_name:24s}  AUC(pre vs vigorous-normal)={p0_a_vig:.3f}   "
          f"AUC(pre vs quiet-normal)={p0_a_quiet:.3f}   "
          f"AUC(pre vs all-normal)={p0_a_all:.3f}   Cohen_d(vs vig)={p0_d_vig:+.2f}")
print("-" * 80)
p0_cz_pre = float(np.nanmean(p0_cz[p0_pre])); p0_cz_ong = float(np.nanmean(p0_cz[p0_ongi]))
print(f"mean centroidZ: pre-impact={p0_cz_pre:.3f} m   on-ground={p0_cz_ong:.3f} m   "
      f"(pre-impact should still be ~upright if the signal is genuinely EARLY)")
p0_head_vig   = p0_auc(p0_disp[p0_pre], p0_disp[p0_vig])
p0_head_quiet = p0_auc(p0_disp[p0_pre], p0_disp[p0_quiet])
p0_head       = min(p0_head_vig, p0_head_quiet)   # verdict on the HARDER tail (worst-case separation)
if p0_head >= 0.70:
    p0_verdict = "STRONG -- thesis supported; proceed to method='score' + logistic onset model"
elif p0_head >= 0.60:
    p0_verdict = "MODERATE/WEAK -- signal exists but marginal; expect limited gains"
else:
    p0_verdict = "NO pre-impact separation -- Doppler dispersion does NOT lead the drop; reconsider"
print(f"VERDICT (disp, pre vs vigorous={p0_head_vig:.3f} / quiet={p0_head_quiet:.3f}, "
      f"min={p0_head:.3f}):  {p0_verdict}")
print("=" * 80)

# --- plot 1: event-aligned average trajectory (the make-or-break visual) ---
p0_off = np.arange(-p0_EVENT_WIN, p0_EVENT_WIN + 1)
p0_dm = np.full((len(p0_F), len(p0_off)), np.nan); p0_zm = np.full_like(p0_dm, np.nan)
for p0_r, f in enumerate(p0_F):
    p0_idx = int(f) + p0_off; p0_ok = (p0_idx >= 0) & (p0_idx < p0_N)
    p0_dm[p0_r, p0_ok] = p0_disp[p0_idx[p0_ok]]; p0_zm[p0_r, p0_ok] = p0_cz[p0_idx[p0_ok]]
p0_dmu = np.nanmean(p0_dm, 0); p0_dsd = np.nanstd(p0_dm, 0); p0_zmu = np.nanmean(p0_zm, 0)
fig, axL = plt.subplots(figsize=(11, 4))
axL.set_xlabel("frames from impact (0 = body hits ground)")
axL.set_ylabel("centroidZ (m)", color="k")
axL.plot(p0_off, p0_zmu, "k-", lw=2, label="centroidZ (mean)")
axL.axvspan(-p0_LOWER_BOUND, -p0_PREDICTION_GAP, color="orange", alpha=0.18, label="pre-impact TP window")
axL.axvline(0, color="red", ls="--", lw=1.5, label="impact")
axL.tick_params(axis="y", labelcolor="k")
axR = axL.twinx(); axR.set_ylabel("Doppler dispersion std(D)  (mean +/- sd)", color="b")
axR.plot(p0_off, p0_dmu, "b-", lw=2)
axR.fill_between(p0_off, p0_dmu - p0_dsd, p0_dmu + p0_dsd, color="b", alpha=0.15)
axR.tick_params(axis="y", labelcolor="b")
axL.set_title("P0: event-aligned mean -- does Doppler dispersion rise while centroidZ is still high?")
axL.legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.show()

# --- plot 2: dispersion distribution by group ---
p0_groups = [("normal", p0_disp[p0_norm]), ("vigorous\nnormal", p0_disp[p0_vig]),
             ("quiet\nnormal", p0_disp[p0_quiet]),
             ("pre-impact", p0_disp[p0_pre]), ("on-ground", p0_disp[p0_ongi])]
plt.figure(figsize=(8, 4))
plt.boxplot([g for _, g in p0_groups], labels=[n for n, _ in p0_groups], showfliers=False)
plt.ylabel("Doppler dispersion std(D)")
plt.title("P0: dispersion by group -- pre-impact should sit ABOVE (vigorous) normal")
plt.tight_layout(); plt.show()

# --- plot 3 (optional): per-fall trajectories ---
if p0_SHOW_PER_FALL and len(p0_F) > 0:
    p0_n = min(p0_MAX_GRID, len(p0_F)); p0_nc = 3; p0_nr = int(np.ceil(p0_n / p0_nc))
    fig, p0_axes = plt.subplots(p0_nr, p0_nc, figsize=(4 * p0_nc, 2.6 * p0_nr), squeeze=False)
    for k in range(p0_nr * p0_nc):
        ax = p0_axes[k // p0_nc][k % p0_nc]
        if k >= p0_n:
            ax.axis("off"); continue
        f = int(p0_F[k]); lo = max(0, f - p0_EVENT_WIN); hi = min(p0_N, f + p0_EVENT_WIN + 1)
        fr = np.arange(lo, hi)
        ax.plot(fr, p0_cz[lo:hi], "k-", lw=1.5)
        ax.axvspan(f - p0_LOWER_BOUND, f - p0_PREDICTION_GAP, color="orange", alpha=0.18)
        ax.axvline(f, color="red", ls="--", lw=1)
        axr = ax.twinx(); axr.plot(fr, p0_disp[lo:hi], "b-", lw=1.2)
        ax.set_title(f"fall {k+1} (impact {f})", fontsize=8)
        ax.tick_params(labelsize=7); axr.tick_params(labelsize=7, labelcolor="b")
    fig.suptitle("P0: per-fall  centroidZ (black) vs Doppler dispersion (blue);  "
                 "orange = pre-impact window, red = impact", fontsize=10)
    plt.tight_layout(); plt.show()

# ----------------------------------------------------------------------------

# Cell 34
# ===== SECTION: Doppler onset classifier (clf_weight) — prereqs: SETUP (cells 1-10) =====
# Leakage-free per-frame fall-onset probability `clf_score_history`, consumed by the clf_weight
# token to scale the effective anomaly threshold. Padding-immune Doppler features; out-of-fold
# StratifiedGroupKFold so every score comes from a model that never saw that fall (stride-1 windows
# overlap 9/10 frames, so a random split would leak). Normal stretches are tiled into fixed L=50
# blocks (balanced folds) and a per-fold train-side radius-9 purge kills the 9-frame seam leak.
# Negatives are DS2-normal only (domain-matched).
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

CLF_LOWER_BOUND  = 10     # pre-impact onset window is [F-CLF_LOWER_BOUND, F-1] (= 1 s @ 10 fps)
CLF_GUARD        = 20     # frames each side of a fall quarantined into its event group
CLF_DOP          = 3      # Doppler channel index in (delta_x, delta_y, z, Doppler)
CLF_K            = 10     # StratifiedGroupKFold folds (90/10 train ratio; shared with the eval stage)
CLF_BLOCK_L      = 50     # normal stretches are tiled into contiguous L=50-pattern blocks
CLF_BLOCK_MIN    = 25     # a trailing block < this many patterns merges into the previous block
CLF_PURGE_RADIUS = 9      # per-fold train-side purge radius (stride-1 frame-footprint overlap = 9)

# Invariant (written against the constants so the two can't drift): the guard band on each side of a
# fall must exceed the onset window + purge radius, so the previous normal block ends >= radius+1
# patterns before the first labeled positive => the fall<->normal seam never needs purging.
assert CLF_GUARD >= CLF_LOWER_BOUND + CLF_PURGE_RADIUS, \
    "CLF_GUARD must cover the onset window + purge radius (20 >= 10+9 = 19)"

_cd   = np.array(inferencedata)                                       # (N, 10, 64, 4)
clf_N = _cd.shape[0]
_F    = np.asarray(sorted(int(f) for f in gt_start_falls), dtype=int) # impact frames
_ong  = set(int(x) for x in gt_predict_frames)                        # on-ground mask

# --- features (padding-immune; same Doppler dispersion the P0 cell validates) ---
_pf_std   = _cd[:, :, :, CLF_DOP].std(axis=2)                         # (N, 10) per-frame std
clf_disp  = _pf_std.mean(axis=1)
_tc       = np.arange(_pf_std.shape[1]) - (_pf_std.shape[1] - 1) / 2.0
clf_slope = (_pf_std * _tc).sum(axis=1) / (_tc ** 2).sum()
clf_vz    = np.asarray(centroidVz_history, dtype=float)
CLF_FEATS = ['disp', 'slope', 'centroidVz']
clf_X     = np.column_stack([clf_disp, clf_slope, clf_vz])

# --- _isfall: connected fall-regions (incl. guard, extended over the on-ground plateau). Computed
# BEFORE the labels so clf_y=0 can be defined as EXACTLY ~_isfall (see the labels block). ---
_isfall = np.zeros(clf_N, dtype=bool)
for f in _F:
    lo = max(0, int(f) - CLF_GUARD)
    hi = int(f)
    while (hi + 1) in _ong:
        hi += 1
    hi = min(clf_N - 1, hi + CLF_GUARD)
    _isfall[lo:hi + 1] = True

# --- labels: 1 = pre-impact onset [F-lb, F-1]; 0 = clean normal = EXACTLY ~_isfall (outside every fall
# region incl. its guard band + on-ground extension); -1 = excluded (the guard bands + on-ground). clf_y=0
# keys off ~_isfall, NOT the symmetric [F-GUARD, F+GUARD]: otherwise the right guard band beyond the
# on-ground plateau (patterns in (F+GUARD, ong_end+GUARD]) would be labeled-0 yet sit INSIDE a fall group,
# where the radius-9 normal<->normal purge can't reach it -- and it lies 1 pattern from the next normal
# block across the group seam, tripping the leakage unit-check. Excluding it (like the left guard band) is
# also the honest label: the post-fall recovery band is ambiguous, not clean normal. ---
clf_y = np.full(clf_N, -1, dtype=int)
clf_y[~_isfall] = 0
for f in _F:
    for i in range(int(f) - CLF_LOWER_BOUND, int(f)):
        if 0 <= i < clf_N and i not in _ong:
            clf_y[i] = 1

# --- groups: each fall-region is one atomic group; each normal stretch is tiled into contiguous
# L=50-pattern blocks (a trailing block < CLF_BLOCK_MIN merges into the previous block ONLY when the
# stretch already has >= 2 blocks). Contiguous-block assignment guarantees a fall's onset is never
# split across groups (which would leak) and that every index belongs to exactly one group. ---
clf_groups = np.full(clf_N, -1, dtype=int)
_blk_is_normal = []
_gid = 0
i = 0
while i < clf_N:
    j = i
    while j < clf_N and _isfall[j] == _isfall[i]:
        j += 1
    if _isfall[i]:                                                    # fall region: one atomic group
        clf_groups[i:j] = _gid; _blk_is_normal.append(False); _gid += 1
    else:                                                            # normal stretch: L=50 blocks
        _starts = list(range(i, j, CLF_BLOCK_L))
        if len(_starts) >= 2 and (j - _starts[-1]) < CLF_BLOCK_MIN:
            _starts.pop()                                            # merge a short trailing block
        for _bi, _s in enumerate(_starts):
            _e = _starts[_bi + 1] if _bi + 1 < len(_starts) else j
            clf_groups[_s:_e] = _gid; _blk_is_normal.append(True); _gid += 1
    i = j
clf_block_is_normal = np.array(_blk_is_normal, dtype=bool)           # gid -> True if a normal block
normal_pattern_mask = ~_isfall                                       # pattern -> in a normal block
assert (clf_groups >= 0).all() and len(clf_block_is_normal) == _gid, \
    "every pattern must belong to exactly one group, one block_is_normal flag per group"

# --- shared partition: StratifiedGroupKFold(10) + per-fold train-side radius-9 purge ---
# StratifiedGroupKFold keeps each group whole-in-fold (so the radius-9 leakage argument is unchanged
# vs plain GroupKFold) AND balances the stratification label across folds. We stratify on per-pattern
# fall-region membership (groups are class-homogeneous: fall groups all-1, normal blocks all-0), so it
# equalizes the label-1 PATTERN mass per fold; ~even fall-EVENT count per fold is an emergent
# consequence of the fall groups being similarly sized (not a direct objective). shuffle=False =>
# deterministic given (strat_y, groups); built once and reused by the eval stage (which never re-splits).
def _purged_folds(groups, normal_mask, strat_y, k=CLF_K, radius=CLF_PURGE_RADIUS):
    """StratifiedGroupKFold split with a per-fold train-side purge of normal patterns within `radius`
    of a normal-test pattern. Only normal-train candidates are measured (to normal-test only), so
    positives are never purged and fall<->normal seams are skipped (the invariant covers them). Test
    sets are the raw splitter test sets => coverage preserved (every pattern scored once)."""
    folds = []
    skf = StratifiedGroupKFold(n_splits=k, shuffle=False)             # deterministic; balances strat_y
    for tr, te in skf.split(np.arange(len(groups)), strat_y, groups=groups):
        te_norm = np.sort(te[normal_mask[te]])                        # normal-block test patterns
        keep = np.ones(len(tr), bool)
        if len(te_norm):
            trn = normal_mask[tr]                                     # which train patterns are normal
            p = tr[trn]                                               # candidate train normals only
            pos = np.searchsorted(te_norm, p)
            dl = np.where(pos > 0,            p - te_norm[np.maximum(pos - 1, 0)],           radius + 1)
            dr = np.where(pos < len(te_norm), te_norm[np.minimum(pos, len(te_norm) - 1)] - p, radius + 1)
            keep[np.where(trn)[0][np.minimum(dl, dr) <= radius]] = False   # purge normal<->normal only
        folds.append((tr[keep], te))
    return folds

CLF_FOLDS = _purged_folds(clf_groups, normal_pattern_mask, _isfall.astype(int))
fold_of = np.empty(clf_N, int)
for _f, (_, _te) in enumerate(CLF_FOLDS):
    fold_of[_te] = _f                                                 # pattern -> fold (groups whole)

# --- out-of-fold prediction: train on labeled (already-purged) train, score ALL held-out indices ---
def _make_clf():
    return LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0,
                              class_weight='balanced', max_iter=5000)

_labeled = clf_y >= 0
clf_score_arr = np.zeros(clf_N)
for _tr, _te in CLF_FOLDS:
    _trl = _tr[_labeled[_tr]]                                         # labeled patterns of the purged train
    # leakage unit-check: no labeled-train pattern within distance < 10 of any labeled-test pattern.
    # Distance 10 is the admissible minimum (radius-9 purge => surviving normal<->normal pairs are
    # >= 10 apart = no shared frame; positive<->anything >= 11 by the guard invariant). A violation is
    # dist <= 9, so the comparator is `dist < 10` (NOT <= 10) — a legitimate exactly-10 pair is fine.
    _tel = _te[_labeled[_te]]
    if len(_trl) and len(_tel):
        _tels = np.sort(_tel)
        _ps   = np.searchsorted(_tels, _trl)
        _dl   = np.where(_ps > 0,           _trl - _tels[np.maximum(_ps - 1, 0)],          10)
        _dr   = np.where(_ps < len(_tels),  _tels[np.minimum(_ps, len(_tels) - 1)] - _trl, 10)
        _dist = np.minimum(_dl, _dr)
        _bad  = np.where(_dist < 10)[0]
        if len(_bad):
            _k = int(_bad[0]); _tri = int(_trl[_k])               # offending train pattern
            _pk = int(_ps[_k])                                    # nearer test pattern (left if _dl<=_dr)
            _tj = int(_tels[_pk - 1]) if (_dl[_k] <= _dr[_k] and _pk > 0) else int(_tels[min(_pk, len(_tels) - 1)])
            raise AssertionError(f"leakage: labeled train pattern within {int(_dist[_k])} (<10) of a "
                                 f"labeled-test pattern (train_idx={_tri}, test_idx={_tj}, dist={int(_dist[_k])})")
    _scaler = StandardScaler().fit(clf_X[_trl])
    _m = _make_clf().fit(_scaler.transform(clf_X[_trl]), clf_y[_trl])
    clf_score_arr[_te] = _m.predict_proba(_scaler.transform(clf_X[_te]))[:, 1]
clf_score_history = clf_score_arr.tolist()   # <-- global consumed by the clf_weight token

# --- diagnostics: OOF AUC, train-vs-OOF gap (overfit), coefficients ---
_pre  = np.array([i for f in _F for i in range(int(f) - CLF_LOWER_BOUND, int(f)) if 0 <= i < clf_N])
_norm = np.where(clf_y == 0)[0]
_bulk = np.abs(_cd[:, :, :, CLF_DOP]).mean(axis=(1, 2))
_quiet  = _norm[_bulk[_norm] <= np.percentile(_bulk[_norm], 34)]   # LOW-motion normals: pre-impact resembles quiescent (not vigorous) motion
_vig    = _norm[_bulk[_norm] >= np.percentile(_bulk[_norm], 66)]   # HIGH-motion normals (top 34%): the original vigorous hard-negative
def _auc(scores, pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[scores[pos], scores[neg]])
_sc_all = StandardScaler().fit(clf_X[_labeled])
_m_all  = _make_clf().fit(_sc_all.transform(clf_X[_labeled]), clf_y[_labeled])
_insample = _m_all.predict_proba(_sc_all.transform(clf_X))[:, 1]
_oof_vig,   _tr_vig   = _auc(clf_score_arr, _pre, _vig),   _auc(_insample, _pre, _vig)
_oof_quiet, _tr_quiet = _auc(clf_score_arr, _pre, _quiet), _auc(_insample, _pre, _quiet)
_oof_all              = _auc(clf_score_arr, _pre, _norm)
print("=" * 80)
print("clf_weight onset classifier  |  leakage-free OOF StratifiedGroupKFold(10), L=50 blocks + radius-9 purge")
print(f"sklearn {sklearn.__version__}")
print("=" * 80)
_n_fall_groups   = int((~clf_block_is_normal).sum())
_n_normal_blocks = int(clf_block_is_normal.sum())
print(f"N={clf_N}  falls={len(_F)}  positives={int((clf_y == 1).sum())}  "
      f"negatives={int((clf_y == 0).sum())}  excluded={int((clf_y == -1).sum())}  groups={_gid} "
      f"(fall-groups={_n_fall_groups}, normal-blocks={_n_normal_blocks})")
print(f"patterns/fold = {[len(_te) for _, _te in CLF_FOLDS]}")
# falls-per-fold: confirms the stratification balanced fall EVENTS (emergent — the splitter equalizes
# label-1 pattern mass; even fall-event count follows from the fall groups being similarly sized).
_allF = np.array(sorted(int(x) for x in gt_start_falls))
assert (~clf_block_is_normal[clf_groups[_allF]]).all(), "every GT fall must land in a fall group (not a normal block)"
_falls_per_fold = np.bincount(fold_of[_allF], minlength=CLF_K)
print(f"falls/fold    = {_falls_per_fold.tolist()}")
assert (_falls_per_fold >= 1).all(), \
    f"every fold must hold >= 1 fall (StratifiedGroupKFold under-balanced): {_falls_per_fold.tolist()}"
print(f"OOF   AUC  pre vs vigorous (top34%) = {_oof_vig:.3f}   pre vs quiet (bot34%) = {_oof_quiet:.3f}   pre vs all-normal = {_oof_all:.3f}")
print(f"train AUC  pre vs vigorous (top34%) = {_tr_vig:.3f}   pre vs quiet (bot34%) = {_tr_quiet:.3f}   "
      f"(train-OOF gap: vig={_tr_vig - _oof_vig:+.3f}, quiet={_tr_quiet - _oof_quiet:+.3f}; large => overfit)")
print("coefficients (standardized): " + ", ".join(f"{k}={v:+.3f}" for k, v in zip(CLF_FEATS, _m_all.coef_[0])))
print("=" * 80)

# ----------------------------------------------------------------------------

# Cell 35
# ===== SECTION: LOFO selector (honest within-DS2 config selection) — prereqs: SETUP + comparison-toolkit + clf_weight classifier cell =====
# Leave-One-Fall-Out over DS2's GT falls under an absolute <=3 FP-cluster budget (out-of-fold). Per fold
# the FULL selection (coarse knob sweep + per-fold FP-budget threshold calibration + tiebreaks) runs on
# the OTHER falls only; the chosen config is then scored on the held-out fall. OOF-TPR is the honest
# headline (NEVER the shipped config's all-50 TPR). anomaly_thr is calibrated per fold on the
# np.arange(0,10,0.1) grid (NOT swept; NOT clamped to the legacy 0.2..2.0 grid). Velocity is swept
# jointly (never pinned). Reuses detect_falls(return_scores=True), find_tpfpfn, lead_time_for_fall.
import collections

LOFO_GAP    = 2                          # prediction_gap to ship at (milestone-3)
LOFO_BUDGET = 3                          # <=3 false-positive clusters total over DS2 (out-of-fold)
_THR_GRID   = np.arange(0.0, 10.0, 0.1)  # SAME grid as cal_roc_anomaly; calibrated thr snaps here
_GPF        = set(int(x) for x in gt_predict_frames)   # on-ground FP-immunity mask (fast membership)

def lofo_knob_grid(method):
    """Coarse knob grid; anomaly_thr is calibrated per fold (NOT here); velocity swept jointly (not
    pinned). scale*=0 included so LOFO can turn a channel off. Deduped on the canonical knob tuple."""
    toks = parse_method(method); m = canonical_method(method)
    has_vw = 'velocity_weight' in toks; has_aw = 'accel_weight' in toks
    has_clf = 'clf_weight' in toks;     has_gate = 'accel_gate' in toks
    seen, grid = set(), []
    for cz in F_CZ_GRID:
        for s in (F_SCALE_GRID_FINE if has_vw else [None]):
            for p in (F_POWER_GRID_FINE if has_vw else [None]):
                for at in (F_ACCEL_GRID if has_gate else [None]):
                    for sa in (F_SCALE_GRID_FINE if has_aw else [None]):
                        for sc in (F_SCALE_GRID_FINE if has_clf else [None]):
                            cfg = {'method': m, 'centroidZ_thr': float(cz)}
                            if has_vw:  cfg['scale'], cfg['power'] = float(s), float(p)
                            if has_gate: cfg['accel_thr'] = at
                            if has_aw:  cfg['scale_accel'] = float(sa)
                            if has_clf: cfg['scale_clf'] = float(sc)
                            key = tuple(sorted((k, repr(v)) for k, v in cfg.items()))
                            if key not in seen:
                                seen.add(key); grid.append(cfg)
    return grid

def _lofo_kwargs(cfg):
    """detect_falls kwargs for a knob cfg (all histories passed; detect_falls uses only those its tokens need)."""
    return dict(method=cfg['method'], centroidZ_thr=cfg['centroidZ_thr'],
                centroidVz_history=centroidVz_history, centroidAz_history=centroidAz_history,
                weight_scale=cfg.get('scale', 1.0), weight_power=cfg.get('power', 1.0),
                accel_thr=cfg.get('accel_thr', None), scale_accel=cfg.get('scale_accel', 0.0),
                clf_score_history=clf_score_history, scale_clf=cfg.get('scale_clf', 0.0))

def lofo_scores(cfg, calc):
    """Per-candidate (det, score) list -- fold/threshold-independent (return_scores)."""
    scored, _ = calc.detect_falls(HVRAE_loss_history, centroidZ_history, 0.0, return_scores=True, **_lofo_kwargs(cfg))
    return scored

def _fp_at(scored, T, gts, calc):
    dets = [d for d, s in scored if s >= T]
    return len(calc.find_tpfpfn(dets, gts, _GPF)[1])

def lofo_calibrate(scored, in_fold_gts, calc, budget=LOFO_BUDGET):
    """Smallest thr on _THR_GRID whose FP-cluster count stays <= budget for ALL higher thr (left edge of
    the top <=budget plateau; FP is non-monotone -> SCAN DIRECTION IS high->low, stop at first violation,
    so `best` keeps being overwritten by ever-smaller feasible thr and ends at the plateau's LEFT edge).
    SHARED CONVENTION: ties resolve to the LEFT EDGE of the top plateau (smallest thr attaining the best score).
    The same convention is used by alofo_calibrate and by eval_select_test/_eval_fold_summaries -- do not
    let them drift: the left edge is the SENSITIVE end (more falls caught, more false alarms), so mixing
    edges across protocols would make a config's win attributable to the tie-break, not the config."""
    best = None
    for T in _THR_GRID[::-1]:
        if _fp_at(scored, float(T), in_fold_gts, calc) <= budget:
            best = float(T)
        else:
            break
    return (best, False) if best is not None else (float(_THR_GRID[-1]), True)

def _tpr_lead(scored, T, gts, calc):
    """(tpr, mean_lead, tp_set) over `gts` at threshold T (full greedy matching; lead over caught only)."""
    dets = [d for d, s in scored if s >= T]
    tp, _, _ = calc.find_tpfpfn(dets, gts, _GPF); tp = set(tp)
    leads = [lead for k in tp for ok, lead in [lead_time_for_fall(dets, int(gts[k]), calc)] if ok]
    return (len(tp) / len(gts) if gts else 0.0), (float(np.mean(leads)) if leads else 0.0), tp

def lofo_select(scored_by_knob, in_fold_gts, calc, budget=LOFO_BUDGET):
    """In-fold-best (cfg_with_thr, scored): max by (TPR, mean_lead, thr[FP headroom], -total_scale)."""
    best_key, best = None, None
    for cfg, scored in scored_by_knob:
        T, infeasible = lofo_calibrate(scored, in_fold_gts, calc, budget)
        if infeasible:
            continue
        tpr, lead, _ = _tpr_lead(scored, T, in_fold_gts, calc)
        tot = cfg.get('scale', 0.0) + cfg.get('scale_accel', 0.0) + cfg.get('scale_clf', 0.0)
        key = (tpr, lead, T, -tot)
        if best_key is None or key > best_key:
            best_key, best = key, (dict(cfg, anomaly_thr=round(T, 1)), scored)
    return best

def _wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def run_lofo(method, gap=LOFO_GAP, budget=LOFO_BUDGET, fold_gts=None, verbose=True):
    """Leave-One-Fall-Out over `fold_gts` (default all 50). Select on the other falls, score the held-out
    one. Returns {method, gap, budget, oof_tpr, ncaught, n, wilson, fold_winners, leads, per_fall}. Per-knob scores
    are precomputed once. The shipped config is decided downstream (mode/median arbitration cell)."""
    calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
    allg = sorted(int(f) for f in gt_start_falls)
    assert len(set(allg)) == len(allg), "duplicate hit-ground frames; per_fall keying unsafe"
    fg = sorted(int(f) for f in (fold_gts if fold_gts is not None else allg))
    knobs = lofo_knob_grid(method)
    scored_by_knob = [(cfg, lofo_scores(cfg, calc)) for cfg in knobs]
    if verbose:
        print(f"[run_lofo] {canonical_method(method)}: {len(knobs)} knob-combos x {len(fg)} folds (gap={gap}, budget<={budget})")
    fold_winners, caught, leads = [], [], []
    per_fall = {}      # Fk -> {'caught': bool, 'lead': float_or_nan}; lets methods be paired by fall id
    for i, Fk in enumerate(fg):
        in_fold = [g for g in fg if g != Fk]
        sel = lofo_select(scored_by_knob, in_fold, calc, budget)
        if sel is None:                     # no feasible config this fold (degenerate)
            fold_winners.append(None); caught.append(0)
            per_fall[Fk] = {'caught': False, 'lead': float('nan')}
            continue
        cfg_k, scored_k = sel
        dets = [d for d, s in scored_k if s >= cfg_k['anomaly_thr']]
        tp, _, _ = calc.find_tpfpfn(dets, allg, _GPF)        # FULL-GT membership (greedy, no length-1 trap)
        is_caught = allg.index(Fk) in set(tp)
        caught.append(1 if is_caught else 0); fold_winners.append(cfg_k)
        lead_val = float('nan')
        if is_caught:
            ok, lead = lead_time_for_fall(dets, Fk, calc)
            if ok: leads.append(lead); lead_val = lead
        per_fall[Fk] = {'caught': bool(is_caught), 'lead': lead_val}
        if verbose and (i + 1) % 10 == 0:
            print(f"  fold {i + 1}/{len(fg)} done")
    n = len(fg); ncaught = sum(caught)
    return dict(method=canonical_method(method), gap=gap, budget=budget,
                oof_tpr=ncaught / n, ncaught=ncaught, n=n, wilson=_wilson(ncaught, n),
                fold_winners=fold_winners, leads=leads, per_fall=per_fall)




# ----------------------------------------------------------------------------

# Cell 36
# --- self cross-check: return_scores filtering must EXACTLY equal detect_falls(threshold=T) on REAL data ---
_chk = compute_metric_early_predict(prediction_gap=LOFO_GAP, lower_bound=5)
_grid_chk = lofo_knob_grid('velocity_weight+accel_weight+clf_weight')
for _cfg in _grid_chk[::max(1, len(_grid_chk) // 5)]:
    _sc = lofo_scores(_cfg, _chk)
    for _T in (0.5, 1.0, 2.0, 5.0):
        _norm, _ = _chk.detect_falls(HVRAE_loss_history, centroidZ_history, _T, **_lofo_kwargs(_cfg))
        assert set(_norm) == set(d for d, s in _sc if s >= _T), "return_scores divergence on real data!"
print("LOFO toolkit ready (return_scores cross-check passed on real data). "
      "Run run_lofo(method) / lofo_cached(method) from the shipping & comparison cells.")


# --- shared all-50 OOF cache: used by BOTH the shipping cell and the §26-28 comparison cells so the heavy
# LOFO computes ONCE per method. Defined here (before both); do NOT re-init LOFO_CACHE downstream. ---
LOFO_CACHE = {}   # (canonical_method, gap, budget) -> run_lofo result (carries per_fall)

def lofo_cached(method, gap=LOFO_GAP, budget=LOFO_BUDGET, verbose=True):
    """run_lofo over ALL 50 falls once per (method, gap, budget); cache by canonical method."""
    key = (canonical_method(method), gap, budget)
    if key not in LOFO_CACHE:
        res = run_lofo(method, gap=gap, budget=budget, fold_gts=None, verbose=verbose)
        assert 'per_fall' in res, "run_lofo must return per_fall (per-fall OOF records)"
        LOFO_CACHE[key] = res
    return LOFO_CACHE[key]

import collections

LOFO_METHODS = ['velocity_weight', 'velocity_weight+accel_weight',
                'velocity_weight+clf_weight', 'velocity_weight+accel_weight+clf_weight']
_KNOB_GRIDS = {'centroidZ_thr': F_CZ_GRID, 'scale': F_SCALE_GRID_FINE, 'power': F_POWER_GRID_FINE,
               'scale_accel': F_SCALE_GRID_FINE, 'scale_clf': F_SCALE_GRID_FINE}

# ----------------------------------------------------------------------------

# Cell 37
# ===== SECTION: LOFO shipping (all-50 OOF; ship the MODE config) — prereqs: LOFO selector cell =====
# NO DEV/TEST split: run leave-one-fall-out over ALL 50 falls (each scored by a config chosen on the other
# 49 -- leakage-free), then SHIP the MODE of the per-fold winning configs, with its anomaly threshold
# re-calibrated to budget B on all 50. The reported HEADLINE is the all-50 OOF-TPR + Wilson CI (NOT the
# shipped config's in-sample TPR -- "shipping a config != reporting performance", evaluation_protocol.md §3).
# Prints every fold's winning config (eyeball selection stability) + the vote-count cluster diagnostic.
# Shares LOFO_CACHE with §27, so the heavy LOFO runs once per method.


def snap_to_grid(v, grid):
    g = [x for x in grid if x is not None]
    return min(g, key=lambda x: abs(x - v)) if g else v

def _knob_only(cfg):
    return {k: v for k, v in cfg.items() if k != 'anomaly_thr'}

def _canon_knob(cfg):
    out = {}
    for k, v in _knob_only(cfg).items():
        out[k] = snap_to_grid(v, _KNOB_GRIDS[k]) if k in _KNOB_GRIDS else v
    return tuple(sorted((k, repr(v)) for k, v in out.items()))

def aggregate_mode(fold_winners):
    """Modal knob config across the per-fold winners (most_common; ties broken by first occurrence)."""
    fw = [w for w in fold_winners if w is not None]
    cnt = collections.Counter(_canon_knob(w) for w in fw)
    top_key, _ = cnt.most_common(1)[0]
    return next(_knob_only(w) for w in fw if _canon_knob(w) == top_key), cnt

def lofo_ship(method, gap=LOFO_GAP, budget=LOFO_BUDGET, verbose=True):
    """All-50 OOF (cached); ship the MODE knob config with its threshold re-calibrated to budget B on all 50."""
    calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
    allg = sorted(int(f) for f in gt_start_falls)
    res = lofo_cached(method, gap=gap, budget=budget, verbose=verbose)        # all 50; shared cache with §27
    mode_knob, votes = aggregate_mode(res['fold_winners'])
    thr, infeasible = lofo_calibrate(lofo_scores(mode_knob, calc), allg, calc, budget)
    ship_cfg = dict(mode_knob, anomaly_thr=round(thr, 1))
    return dict(method=canonical_method(method), res=res, ship_cfg=ship_cfg,
                votes=votes, infeasible=infeasible)

def print_fold_winners(ship):
    """One line per hold-out fold: held-out fall F, caught (OOF), lead, and the winning knob config
    (selected on the OTHER 49). fold_winners[i] <-> i-th sorted held-out fall (aligned in run_lofo)."""
    res = ship['res']; pf = res['per_fall']; fw = res['fold_winners']
    print(f"  --- per-fold OOF winning configs ({len(pf)} folds; each chosen on the other {len(pf) - 1}) ---")
    for F, cfg in zip(sorted(pf), fw):
        rec = pf[F]
        c = 'Y' if rec['caught'] else '.'
        lead = f"{rec['lead']:.0f}" if (rec['caught'] and np.isfinite(rec['lead'])) else '-'
        if cfg is None:
            print(f"    F={F:5d}  caught={c}  lead={lead:>3s}  cfg=<none feasible>")
        else:
            knob = ", ".join(f"{k}={v}" for k, v in sorted(_knob_only(cfg).items()))
            print(f"    F={F:5d}  caught={c}  lead={lead:>3s}  thr={cfg.get('anomaly_thr')}  [{knob}]")

def print_cluster_diagnostic(ship):
    print(f"  --- config-cluster (stability) diagnostic over {ship['res']['n']} fold winners ---")
    ship_key = _canon_knob(ship['ship_cfg'])
    for key, n in ship['votes'].most_common():
        lbl = ", ".join(f"{k}={v}" for k, v in sorted(dict(key).items()))
        tag = "  <- SHIPPED (mode)" if key == ship_key else ""
        print(f"    #cfg[{lbl}] = {n}{tag}")

def report_ship(ship):
    d = ship['res']
    print(f"\n################  LOFO SHIP  [{ship['method']}]  gap={d['gap']}  budget<={d['budget']}  ################")
    print(f"  all-50 OOF-TPR (HEADLINE) = {d['oof_tpr']:.3f}  ({d['ncaught']}/{d['n']})  "
          f"Wilson95% [{d['wilson'][0]:.3f},{d['wilson'][1]:.3f}]   "
          f"lead(frames) n={len(d['leads'])} counts={dict(collections.Counter(d['leads']))}")
    inf = "   [INFEASIBLE: budget unmet on all 50]" if ship['infeasible'] else ""
    print(f"  SHIPPED (mode) cfg = {ship['ship_cfg']}{inf}")
    print("  (Shipped = MODE of the per-fold winners, threshold re-calibrated to budget B on all 50; the")
    print("   reported number is the all-50 OOF-LOFO TPR, NOT the shipped config's in-sample TPR.)")
    print_fold_winners(ship)
    print_cluster_diagnostic(ship)


# ----------------------------------------------------------------------------

# Cell 38

LOFO_SHIP = {}
for _m in LOFO_METHODS:
    LOFO_SHIP[_m] = lofo_ship(_m, verbose=True)
    report_ship(LOFO_SHIP[_m])

# ----------------------------------------------------------------------------

# Cell 39
# ===== SECTION (A-LOFO §1): LOFO-ACCURACY selector — MIRRORS the LOFO selector cell — prereqs: SETUP + comparison-toolkit + clf classifier + LOFO selector/shipping cells =====
# Stage 1 of 7 in an Accuracy-objective mirror of the ENTIRE LOFO program path. Each stage is its own cell
# and mirrors exactly one original LOFO cell, so the Accuracy LOFO's results pass through every check,
# comparison and diagram the FP-budget LOFO's results do:
#
#   A-LOFO §1 selector          <- mirrors "LOFO selector" cell        (run_lofo   -> run_alofo)
#   A-LOFO §2 cross-check+cache <- mirrors "LOFO self cross-check"     (lofo_cached-> alofo_cached)
#   A-LOFO §3 shipping fns      <- mirrors "LOFO shipping"             (lofo_ship  -> alofo_ship)
#   A-LOFO §4 run              <- mirrors "LOFO_SHIP = {} ..." run     (LOFO_SHIP  -> ALOFO_SHIP)
#   A-LOFO §5 head-to-head     <- mirrors "LOFO head-to-head" (§ parked there; ACTIVE here) + its 2 diagrams
#   A-LOFO §6 two-metric OOF   <- mirrors "§26 OOF comparison toolkit" (parked there; ACTIVE here)
#   A-LOFO §7 headline table   <- mirrors "§27 OOF single-method table"(parked there; ACTIVE here)
#   A-LOFO §8 cross-objective  <- NEW: budget-LOFO vs Accuracy-LOFO, paired on the same 50 falls
#
# THE ONLY SEMANTIC CHANGE anywhere in the mirror is the per-fold selection objective:
#
#   LOFO:   anomaly_thr := left edge of the top FP<=LOFO_BUDGET plateau   [a CONSTRAINT]
#           winner      := max (TPR, mean_lead, thr, -total_scale) over FEASIBLE configs
#   HERE:   anomaly_thr := argmax Accuracy over _THR_GRID                 [an OBJECTIVE]
#           winner      := max (ACC, mean_lead, thr, -total_scale)   <- only TPR -> Accuracy
# BOTH resolve a tie the SAME way -- SHARED CONVENTION: ties go to the LEFT EDGE of the top plateau (the
# smallest threshold attaining the best score), also used by eval_select_test/_eval_fold_summaries (§29).
# The left edge is the SENSITIVE end (more falls caught, more false alarms); keeping every protocol on the
# same edge is what makes a config's win attributable to the config and not to the tie-break.
#
# Everything else is identical and mostly REUSED VERBATIM from the LOFO cells: same leave-one-fall-out
# folding over the 50 DS2 falls, same lofo_knob_grid, same lofo_scores/_lofo_kwargs detect_falls pass, same
# _THR_GRID, same _tpr_lead/_wilson, same find_tpfpfn held-out scoring on the FULL GT, same aggregate_mode
# MODE shipping, same LOFO_METHODS roster, same OOF-TPR + Wilson headline.
#
# WHY A NEW NEGATIVE POOL: Accuracy needs TN, and LOFO's cluster-FP counting has none. So the negatives are
# the normal L=50 blocks from the clf cell (clf_groups / clf_block_is_normal -- already a LOFO-cell prereq):
# a block is FP iff >=1 of its patterns fires. That is exactly the confusion-matrix eval's (§29) block-FP
# labeling, but WITHOUT §29's StratifiedGroupKFold -- the folding here stays leave-one-FALL-out. This cell
# is therefore self-contained w.r.t. §29 (which runs later); every global it creates is _alofo_*/ALOFO_*-
# prefixed and clobbers nothing.
#
# THREE HONEST CAVEATS (read before quoting a number):
#  1. Accuracy changes the SELECTION, not the headline. LOFO's held-out unit is ONE fall and carries no
#     negatives, so a pooled held-out matrix would be FP=TN=0 and its Accuracy would collapse to the
#     OOF-TPR. The headline stays OOF-TPR (directly comparable to the LOFO cell's); the shipped config's
#     all-50 block-FP / (TP-FP) is printed beside it so the false-alarm side stays visible.
#  2. Accuracy ~ const + (TP-FP)/N with N = 49 falls + ALOFO_NB normal blocks (TN is a huge near-constant),
#     so it is compressed near 100% and is really a (TP-FP) PROXY -- the in-fold TP/FP are printed raw.
#  3. Negatives are NOT held out (every fold selects against all blocks). That is inherited, not new:
#     lofo_calibrate likewise counts FP over the whole series every fold. The falls -- the folding unit --
#     are held out properly.
# DEVIATION (performance, not semantics): flags are precomputed once per knob (`_alofo_prep`) instead of
# recomputed inside calibrate, mirroring how the LOFO cell precomputes `scored_by_knob` once.
import collections

# --- negatives: normal L=50 blocks + their inclusive pattern spans (mirrors §29's block metadata; recomputed
# --- here so this cell does not depend on §29). Namespaced _alofo_* so it clobbers nothing.
_alofo_allF = np.array(sorted(int(x) for x in gt_start_falls))
assert (~clf_block_is_normal[clf_groups[_alofo_allF]]).all(), \
    "every GT fall must land in a fall group (not a normal block)"
_alofo_normal_gids = [int(g) for g in range(len(clf_block_is_normal)) if clf_block_is_normal[g]]
_alofo_lo, _alofo_hi = {}, {}
_a_order = np.argsort(clf_groups, kind='stable')                   # group patterns -> contiguous runs
_a_sg    = clf_groups[_a_order]
_a_edges = np.r_[0, np.where(np.diff(_a_sg) != 0)[0] + 1, len(_a_sg)]
for _a, _b in zip(_a_edges[:-1], _a_edges[1:]):
    _g = int(_a_sg[_a])
    if clf_block_is_normal[_g]:
        _idx = _a_order[_a:_b]
        _alofo_lo[_g] = int(_idx.min()); _alofo_hi[_g] = int(_idx.max())
ALOFO_NB = len(_alofo_normal_gids)
print(f"[A-LOFO §1] negatives: {ALOFO_NB} normal L={CLF_BLOCK_L} blocks; positives: {len(_alofo_allF)} falls "
      f"(leave-one-FALL-out folding, exactly as the LOFO cell; blocks shared across folds)")


def alofo_flags(scored, calc):
    """Per-fall and per-block FLAG VALUES from a knob's fold/threshold-independent (det, score) list.
    Fall F is flagged at anomaly_thr T iff max score over dets in the CAUSAL window
    [F - calc.lower_bound, F - calc.prediction_gap] >= T -- window read from `calc`, never hardcoded, so it
    tracks lead_time_for_fall / find_tpfpfn. Normal block g is flagged iff max score over dets in
    [_alofo_lo[g], _alofo_hi[g]] >= T. Both windows INCLUSIVE (left-search on lo, right-search on hi).
    Returns (fF, bv): the fall->flag dict (subset per fold) and the SORTED per-block flag array."""
    if len(scored):
        d = np.array([x[0] for x in scored]); s = np.array([x[1] for x in scored], dtype=float)
        o = np.argsort(d); d, s = d[o], s[o]
    else:
        d = np.array([], dtype=int); s = np.array([], dtype=float)

    def mx(lo, hi):                                                # max score over dets in INCLUSIVE [lo, hi]
        a = np.searchsorted(d, lo, 'left'); b = np.searchsorted(d, hi, 'right')
        return float(s[a:b].max()) if b > a else -np.inf

    fF = {int(F): mx(int(F) - calc.lower_bound, int(F) - calc.prediction_gap) for F in _alofo_allF}
    bv = np.sort(np.array([mx(_alofo_lo[g], _alofo_hi[g]) for g in _alofo_normal_gids], dtype=float))
    return fF, bv


def _alofo_acc_grid(fF, bv, in_fold_gts, grid=_THR_GRID):
    """Vectorized (Accuracy, TP, FP) over the whole `grid` for one knob: TP/FN from `in_fold_gts` only
    (the folding unit), FP/TN from ALL normal blocks (as LOFO counts FP over the whole series every fold).
    #{flag >= T} = n - searchsorted(sorted_flags, T, 'left'): side='left' is LOAD-BEARING -- it counts
    flags STRICTLY LESS than T, so n - that = #{>= T}, matching detect_falls' `loss >= thr` at ties
    ('right' would give #{> T} and break the >= equivalence). -inf flags never count at T >= 0."""
    fv = np.sort(np.array([fF[int(F)] for F in in_fold_gts], dtype=float)) if len(in_fold_gts) \
        else np.array([], dtype=float)
    nf, nb = len(fv), len(bv)
    TP = nf - np.searchsorted(fv, grid, side='left')               # in-fold falls flagged
    FP = nb - np.searchsorted(bv, grid, side='left')               # normal blocks flagged
    n  = nf + nb
    acc = (TP + (nb - FP)) / n if n else np.zeros(len(grid), dtype=float)
    return acc, TP, FP


def alofo_calibrate(fF, bv, in_fold_gts):
    """The LOFO-Accuracy analogue of lofo_calibrate: return the _THR_GRID threshold MAXIMIZING in-fold
    Accuracy. SHARED CONVENTION: ties resolve to the LEFT EDGE of the top plateau (smallest thr attaining the best score).
    Implemented as max by (acc, -thr) so a tie picks the SMALLEST tied threshold -- matching
    lofo_calibrate's high->low scan and eval_select_test/_eval_fold_summaries. Never infeasible (Accuracy
    is always defined), so -- unlike lofo_calibrate -- no config is ever dropped from a fold.
    Returns (T, acc, tp, fp)."""
    acc, TP, FP = _alofo_acc_grid(fF, bv, in_fold_gts)
    # ties -> LEFT edge of the top plateau: negate thr so the max prefers the smallest tied threshold.
    t = max(range(len(_THR_GRID)), key=lambda i: (float(acc[i]), -float(_THR_GRID[i])))
    return float(_THR_GRID[t]), float(acc[t]), int(TP[t]), int(FP[t])


def alofo_select(prepped_by_knob, in_fold_gts, calc):
    """In-fold-best (cfg_with_thr, scored, acc, tp, fp): max by (ACC, mean_lead, thr, -total_scale).
    Structurally identical to lofo_select -- the ONLY changes are the first key element (TPR -> Accuracy)
    and the absence of the `infeasible` skip. `_tpr_lead` (LOFO cell) is reused verbatim for the lead."""
    best_key, best = None, None
    for cfg, scored, fF, bv in prepped_by_knob:
        T, acc, tp, fp = alofo_calibrate(fF, bv, in_fold_gts)
        _, lead, _ = _tpr_lead(scored, T, in_fold_gts, calc)
        tot = cfg.get('scale', 0.0) + cfg.get('scale_accel', 0.0) + cfg.get('scale_clf', 0.0)
        key = (acc, lead, T, -tot)
        if best_key is None or key > best_key:
            best_key, best = key, (dict(cfg, anomaly_thr=round(T, 1)), scored, acc, tp, fp)
    return best


def _alofo_prep(method, calc):
    """Per-knob precompute: scored (the expensive detect_falls pass) + (fF, bv) flags. Mirrors the LOFO
    cell's `scored_by_knob = [(cfg, lofo_scores(cfg, calc)) for cfg in knobs]`, with the flags folded in."""
    prepped = []
    for cfg in lofo_knob_grid(method):                             # SAME grid as LOFO
        sc = lofo_scores(cfg, calc)                                # SAME detect_falls(return_scores) pass
        fF, bv = alofo_flags(sc, calc)
        prepped.append((cfg, sc, fF, bv))
    return prepped


def run_alofo(method, gap=LOFO_GAP, fold_gts=None, verbose=True):
    """Leave-One-Fall-Out over `fold_gts` (default all 50), selecting by ACCURACY. Select on the other
    falls, score the held-out one. Mirrors run_lofo exactly, INCLUDING the held-out scoring path
    (find_tpfpfn greedy match against the FULL GT list), so oof_tpr is directly comparable to run_lofo's.
    NOTE the deliberate asymmetry, inherited from LOFO: SELECTION uses the causal window-max flag (needed
    for a confusion matrix), while HELD-OUT SCORING uses find_tpfpfn's greedy cluster match.
    Returns run_lofo's dict shape with `budget` replaced by `objective='accuracy'`, plus per-fold
    sel_acc / sel_tp / sel_fp (the winning config's IN-FOLD selection numbers)."""
    calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
    allg = sorted(int(f) for f in gt_start_falls)
    assert len(set(allg)) == len(allg), "duplicate hit-ground frames; per_fall keying unsafe"
    fg = sorted(int(f) for f in (fold_gts if fold_gts is not None else allg))
    prepped = _alofo_prep(method, calc)
    if verbose:
        print(f"[run_alofo] {canonical_method(method)}: {len(prepped)} knob-combos x {len(fg)} folds "
              f"(gap={gap}, objective=ACCURACY over {len(fg) - 1} in-fold falls + {ALOFO_NB} normal blocks)")
    fold_winners, caught, leads = [], [], []
    sel_acc, sel_tp, sel_fp = [], [], []
    per_fall = {}      # Fk -> {'caught': bool, 'lead': float_or_nan}; lets methods be paired by fall id
    for i, Fk in enumerate(fg):
        in_fold = [g for g in fg if g != Fk]
        sel = alofo_select(prepped, in_fold, calc)
        if sel is None:                     # empty knob grid (degenerate); mirrors run_lofo's guard
            fold_winners.append(None); caught.append(0)
            sel_acc.append(float('nan')); sel_tp.append(0); sel_fp.append(0)
            per_fall[Fk] = {'caught': False, 'lead': float('nan')}
            continue
        cfg_k, scored_k, acc_k, tp_k, fp_k = sel
        sel_acc.append(acc_k); sel_tp.append(tp_k); sel_fp.append(fp_k)
        dets = [d for d, s in scored_k if s >= cfg_k['anomaly_thr']]
        tp, _, _ = calc.find_tpfpfn(dets, allg, _GPF)              # FULL-GT membership (greedy, no length-1 trap)
        is_caught = allg.index(Fk) in set(tp)
        caught.append(1 if is_caught else 0); fold_winners.append(cfg_k)
        lead_val = float('nan')
        if is_caught:
            ok, lead = lead_time_for_fall(dets, Fk, calc)
            if ok: leads.append(lead); lead_val = lead
        per_fall[Fk] = {'caught': bool(is_caught), 'lead': lead_val}
        if verbose and (i + 1) % 10 == 0:
            print(f"  fold {i + 1}/{len(fg)} done")
    n = len(fg); ncaught = sum(caught)
    return dict(method=canonical_method(method), gap=gap, objective='accuracy',
                oof_tpr=ncaught / n, ncaught=ncaught, n=n, wilson=_wilson(ncaught, n),
                fold_winners=fold_winners, leads=leads, per_fall=per_fall,
                sel_acc=sel_acc, sel_tp=sel_tp, sel_fp=sel_fp)


print("[A-LOFO §1] selector ready (alofo_flags, _alofo_acc_grid, alofo_calibrate, alofo_select, run_alofo). "
      "Objective = ACCURACY; folding = leave-one-fall-out, identical to the LOFO cell.")


# ----------------------------------------------------------------------------

# Cell 40
# ===== SECTION (A-LOFO §2): self cross-check + all-50 OOF cache — MIRRORS the LOFO self-cross-check cell — prereqs: A-LOFO §1 =====
# The LOFO cell's cross-check asserts that `return_scores` filtering EXACTLY equals detect_falls(threshold=T)
# on REAL data, then defines the shared all-50 cache. This mirror does BOTH, and adds the checks that are
# specific to the Accuracy machinery (the LOFO path has no confusion matrix, so it cannot have these):
#   C1  return_scores parity -- same invariant as the LOFO cell, re-asserted on the accuracy path's knobs.
#   C2  FLAG parity: alofo_flags' per-fall / per-block window maxima must reproduce a NAIVE recount from the
#       thresholded detection list (the vectorized searchsorted counting is the whole basis of selection).
#   C3  ACC parity: the vectorized _alofo_acc_grid must equal a scalar (TP+TN)/N recount at sampled thresholds.
#   C4  CALIBRATE optimality: alofo_calibrate must return the true argmax of the Accuracy grid, and on ties
#       the SMALLEST such threshold -- the LEFT EDGE of the top plateau (the shared convention, matching
#       lofo_calibrate's high->low scan and eval_select_test/_eval_fold_summaries).
#   C5  WINDOW parity: the fall flag window must be exactly lead_time_for_fall's window, so "flagged" and
#       "has a lead" cannot disagree -- checked against lead_time_for_fall itself on real detections.
_achk = compute_metric_early_predict(prediction_gap=LOFO_GAP, lower_bound=5)
_agrid_chk = lofo_knob_grid('velocity_weight+accel_weight+clf_weight')
_asample = _agrid_chk[::max(1, len(_agrid_chk) // 5)]
_achk_allg = sorted(int(f) for f in gt_start_falls)
_n_c1 = _n_c2 = _n_c3 = _n_c4 = _n_c5 = 0

for _cfg in _asample:
    _sc = lofo_scores(_cfg, _achk)
    _fF, _bv = alofo_flags(_sc, _achk)

    # C1: return_scores filtering == detect_falls(threshold=T)   [the LOFO cell's invariant, verbatim]
    for _T in (0.5, 1.0, 2.0, 5.0):
        _norm, _ = _achk.detect_falls(HVRAE_loss_history, centroidZ_history, _T, **_lofo_kwargs(_cfg))
        assert set(_norm) == set(d for d, s in _sc if s >= _T), "return_scores divergence on real data!"
        _n_c1 += 1

    for _T in (0.5, 1.0, 2.0, 5.0):
        _dets = [d for d, s in _sc if s >= _T]
        _dset = set(_dets)

        # C2: flag-based membership == naive recount over the thresholded detection list
        _lo_c, _hi_c = _achk.lower_bound, _achk.prediction_gap
        for _F in _achk_allg:
            _naive = any((_F - _lo_c) <= d <= (_F - _hi_c) for d in _dset)
            assert (_fF[int(_F)] >= _T) == _naive, \
                f"fall-flag divergence at F={_F}, T={_T}: flag={_fF[int(_F)]} naive={_naive}"
            _n_c2 += 1
        _naive_fp = sum(1 for g in _alofo_normal_gids
                        if any(_alofo_lo[g] <= d <= _alofo_hi[g] for d in _dset))
        _ti = int(np.argmin(np.abs(_THR_GRID - _T)))
        _acc_v, _TP_v, _FP_v = _alofo_acc_grid(_fF, _bv, _achk_allg)
        assert int(_FP_v[_ti]) == _naive_fp, \
            f"block-FP divergence at T={_T}: vectorized={_FP_v[_ti]} naive={_naive_fp}"
        _n_c2 += 1

        # C3: vectorized Accuracy == scalar (TP+TN)/N recount
        _tp_n = sum(1 for _F in _achk_allg if _fF[int(_F)] >= float(_THR_GRID[_ti]))
        _fp_n = int((_bv >= float(_THR_GRID[_ti])).sum())
        _N = len(_achk_allg) + len(_bv)
        _acc_n = (_tp_n + (len(_bv) - _fp_n)) / _N
        assert abs(float(_acc_v[_ti]) - _acc_n) < 1e-12, \
            f"Accuracy divergence at T={_THR_GRID[_ti]}: vec={_acc_v[_ti]} scalar={_acc_n}"
        assert int(_TP_v[_ti]) == _tp_n and int(_FP_v[_ti]) == _fp_n
        _n_c3 += 1

        # C5: the fall flag window == lead_time_for_fall's window (flagged <=> has a finite lead)
        for _F in _achk_allg:
            _ok, _ld = lead_time_for_fall(_dets, int(_F), _achk)
            assert _ok == (_fF[int(_F)] >= _T), \
                f"flag/lead window mismatch at F={_F}, T={_T}: flag={_fF[int(_F)] >= _T} lead_ok={_ok}"
            _n_c5 += 1

    # C4: alofo_calibrate returns the TRUE argmax, with the LEFT-EDGE (smaller-threshold) tie-break
    for _hold in (None, _achk_allg[0], _achk_allg[len(_achk_allg) // 2], _achk_allg[-1]):
        _infold = [g for g in _achk_allg if g != _hold]
        _T_sel, _acc_sel, _tp_sel, _fp_sel = alofo_calibrate(_fF, _bv, _infold)
        _accs, _, _ = _alofo_acc_grid(_fF, _bv, _infold)
        _best = float(np.max(_accs))
        assert abs(_acc_sel - _best) < 1e-12, f"calibrate not argmax: got {_acc_sel}, best {_best}"
        _ties = [float(_THR_GRID[i]) for i in range(len(_THR_GRID)) if abs(float(_accs[i]) - _best) < 1e-12]
        assert abs(_T_sel - min(_ties)) < 1e-12, \
            f"calibrate tie-break must pick the SMALLEST tied thr (left edge of the top plateau): " \
            f"got {_T_sel}, expected {min(_ties)}"
        _n_c4 += 1

print(f"[A-LOFO §2] cross-checks PASSED on real data over {len(_asample)} knob configs:")
print(f"    C1 return_scores parity      : {_n_c1:5d} assertions")
print(f"    C2 flag vs naive recount     : {_n_c2:5d} assertions")
print(f"    C3 vectorized-Accuracy parity: {_n_c3:5d} assertions")
print(f"    C4 calibrate argmax+LEFT-edge: {_n_c4:5d} assertions")
print(f"    C5 flag window == lead window: {_n_c5:5d} assertions")


# --- all-50 OOF cache (the LOFO-acc analogue of LOFO_CACHE; SEPARATE dict, no key collision, so the
# --- FP-budget and Accuracy paths never overwrite each other's cached runs) ---
ALOFO_CACHE = {}   # (canonical_method, gap) -> run_alofo result (carries per_fall)

def alofo_cached(method, gap=LOFO_GAP, verbose=True):
    """run_alofo over ALL 50 falls once per (method, gap); cache by canonical method.
    Mirrors lofo_cached (which also keys on budget -- there is no budget here)."""
    key = (canonical_method(method), gap)
    if key not in ALOFO_CACHE:
        res = run_alofo(method, gap=gap, fold_gts=None, verbose=verbose)
        assert 'per_fall' in res, "run_alofo must return per_fall (per-fall OOF records)"
        ALOFO_CACHE[key] = res
    return ALOFO_CACHE[key]

print("[A-LOFO §2] toolkit ready (cross-checks passed on real data). "
      "Run run_alofo(method) / alofo_cached(method) from the shipping & comparison cells.")


# ----------------------------------------------------------------------------

# Cell 41
# ===== SECTION (A-LOFO §3): LOFO-ACCURACY shipping functions — MIRRORS the LOFO shipping cell — prereqs: A-LOFO §2 =====
# NO DEV/TEST split: run leave-one-fall-out over ALL 50 falls (each scored by a config chosen on the other
# 49 -- leakage-free), then SHIP the MODE of the per-fold winning configs, with its anomaly threshold
# RE-CALIBRATED BY MAX-ACCURACY on all 50 (where the LOFO cell re-calibrates to budget B). The reported
# HEADLINE is the all-50 OOF-TPR + Wilson CI (NOT the shipped config's in-sample TPR -- "shipping a config
# != reporting performance", evaluation_protocol.md §3). Prints every fold's winning config (eyeball
# selection stability) + the vote-count cluster diagnostic, exactly as the LOFO shipping cell does.
#
# REUSED VERBATIM from the LOFO shipping cell (identical semantics, so they are NOT re-implemented):
#   snap_to_grid, _knob_only, _canon_knob, aggregate_mode  -- MODE-of-fold-winners aggregation
#   print_fold_winners, print_cluster_diagnostic           -- they read only res/per_fall/votes/ship_cfg
# Only `lofo_ship` -> `alofo_ship` and `report_ship` -> `report_ship_alofo` need Accuracy-specific versions.
import collections

def alofo_ship(method, gap=LOFO_GAP, verbose=True):
    """All-50 OOF (cached); ship the MODE knob config with its threshold re-calibrated by MAXIMIZING
    Accuracy on all 50 falls + all blocks. Mirrors lofo_ship (which re-calibrates to budget B on all 50);
    reuses the LOFO cell's aggregate_mode verbatim. Also returns the shipped config's all-50 cells.
    Note there is no `infeasible` flag: max-Accuracy always yields a threshold (no budget to miss)."""
    calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
    allg = sorted(int(f) for f in gt_start_falls)
    res = alofo_cached(method, gap=gap, verbose=verbose)            # all 50; shared ALOFO_CACHE
    mode_knob, votes = aggregate_mode(res['fold_winners'])          # LOFO cell, reused verbatim
    fF, bv = alofo_flags(lofo_scores(mode_knob, calc), calc)
    thr, acc, tp, fp = alofo_calibrate(fF, bv, allg)                # re-calibrate on ALL 50
    ship_cfg = dict(mode_knob, anomaly_thr=round(thr, 1))
    return dict(method=canonical_method(method), res=res, ship_cfg=ship_cfg, votes=votes,
                ship_acc=acc, ship_tp=tp, ship_fp=fp)


def report_ship_alofo(ship):
    """Mirror of report_ship, with the FP-budget line replaced by the Accuracy line. Reuses the LOFO cell's
    print_fold_winners / print_cluster_diagnostic verbatim (they read only res/per_fall/votes/ship_cfg)."""
    d = ship['res']
    print(f"\n################  A-LOFO SHIP  [{ship['method']}]  gap={d['gap']}  "
          f"objective=ACCURACY  ################")
    print(f"  all-50 OOF-TPR (HEADLINE) = {d['oof_tpr']:.3f}  ({d['ncaught']}/{d['n']})  "
          f"Wilson95% [{d['wilson'][0]:.3f},{d['wilson'][1]:.3f}]   "
          f"lead(frames) n={len(d['leads'])} counts={dict(collections.Counter(d['leads']))}")
    _sa = [a for a in d['sel_acc'] if np.isfinite(a)]
    if _sa:
        print(f"  in-fold SELECTION Accuracy across folds: mean={np.mean(_sa):.4f} "
              f"min={np.min(_sa):.4f} max={np.max(_sa):.4f}  "
              f"(over {d['n'] - 1} falls + {ALOFO_NB} blocks; ~const+(TP-FP)/N => a (TP-FP) proxy)")
        print(f"  in-fold SELECTION cells across folds:    TP mean={np.mean(d['sel_tp']):.1f}  "
              f"block-FP mean={np.mean(d['sel_fp']):.1f}  (TP-FP) mean="
              f"{np.mean(np.array(d['sel_tp']) - np.array(d['sel_fp'])):.1f}")
    print(f"  SHIPPED (mode) cfg = {ship['ship_cfg']}")
    print(f"  shipped cfg on ALL 50 @ its thr: Acc={ship['ship_acc']:.4f}  "
          f"TP={ship['ship_tp']}/{d['n']}  block-FP={ship['ship_fp']}/{ALOFO_NB}  "
          f"(TP-FP)={ship['ship_tp'] - ship['ship_fp']}   [IN-SAMPLE -- diagnostic only]")
    print("  (Shipped = MODE of the per-fold winners, threshold re-calibrated by max-Accuracy on all 50;")
    print("   the HEADLINE is the all-50 OOF-LOFO TPR, NOT the shipped config's in-sample numbers.)")
    print_fold_winners(ship)                                        # LOFO cell, reused verbatim
    print_cluster_diagnostic(ship)                                  # LOFO cell, reused verbatim


def alofo_shipped_cfg(method):
    """Mirror of lofo_shipped_cfg (defined in the LOFO head-to-head cell)."""
    return ALOFO_SHIP[method]['ship_cfg']


print("[A-LOFO §3] shipping ready (alofo_ship, report_ship_alofo, alofo_shipped_cfg). "
      "Reuses aggregate_mode / print_fold_winners / print_cluster_diagnostic from the LOFO shipping cell.")


# ----------------------------------------------------------------------------

# Cell 42
# ===== SECTION (A-LOFO §4): run the Accuracy LOFO + report — MIRRORS the LOFO "LOFO_SHIP = {} ..." run cell — prereqs: A-LOFO §3 =====
# Same roster (LOFO_METHODS) and same loop shape as the LOFO run cell, so the two paths are compared on an
# identical method set. Populates ALOFO_SHIP (the ALOFO_CACHE-backed analogue of LOFO_SHIP).
# COST NOTE: identical to the LOFO run -- the knob grid is the same, plus one cheap alofo_flags pass per
# knob. The triple velocity_weight+accel_weight+clf_weight dominates (~1875 knob-combos x 50 folds).
ALOFO_SHIP = {}
for _m in LOFO_METHODS:                                            # SAME roster as the LOFO run cell
    ALOFO_SHIP[_m] = alofo_ship(_m, verbose=True)
    report_ship_alofo(ALOFO_SHIP[_m])


# ----------------------------------------------------------------------------

# Cell 43
# ===== SECTION (A-LOFO §5): head-to-head comparison + diagrams — MIRRORS the LOFO head-to-head cell — prereqs: A-LOFO §4 =====
# Each method's A-LOFO-SHIPPED config (gap=2) evaluated over all 50 DS2 falls, compared head-to-head vs the
# velocity_weight baseline (which falls each catches; FP; disagreement sets), then the SAME TWO DIAGRAMS the
# LOFO head-to-head cell renders (report_tpfn -> per-fall caught/missed windows; report_fp -> FP-cluster
# windows), reusing compare_pair / report_tpfn / report_fp verbatim.
# NOTE: per-method TP/FP/FN HERE are IN-SAMPLE over all 50 (diagnostic only); the honest generalization
# number is the all-50 OOF-TPR printed by A-LOFO §4.
# PARITY NOTE: the LOFO original is PARKED (commented out) in the notebook; this mirror is ACTIVE so the
# Accuracy path actually produces the comparison + diagrams. To compare like-for-like, uncomment the LOFO
# head-to-head cell -- both then use the same helpers on their own shipped configs.
# GLOBAL SIDE EFFECT (inherited from the original, which does the same): run_config reads the global `calc`
# and report_tpfn reads the global `prediction_gap`, so both are (re)set here to the LOFO gap.
calc = compute_metric_early_predict(prediction_gap=LOFO_GAP, lower_bound=5)   # global, used by run_config
prediction_gap = LOFO_GAP                                                    # global, used by report_tpfn

def _as_top_alofo(cfg):
    """Wrap a single shipped cfg into compare_pair's {'F1':[cfg],'F2':[cfg]} structure (F1==F2 here)."""
    return {'F1': [cfg], 'F2': [cfg]}

_aallg = sorted(int(f) for f in gt_start_falls)
print("=" * 90)
print(f"A-LOFO SHIPPED configs -- head-to-head (gap={LOFO_GAP}, objective=ACCURACY). Per-method TP/FP/FN are")
print("IN-SAMPLE over all 50 (diagnostic); the honest number is the all-50 OOF-TPR from A-LOFO §4.")
print("=" * 90)
_alofo_summary = {}
for m in LOFO_METHODS:
    cfg = alofo_shipped_cfg(m)
    dets, tp, fp, fn = run_config(HVRAE_loss_history, cfg)
    caught = set(int(_aallg[t]) for t in tp)
    _alofo_summary[m] = dict(cfg=cfg, caught=caught, tp=len(tp), fp=len(fp), fn=len(fn))
    print(f"\n[{m}]  TP={len(tp):2d}  FP={len(fp):2d}  FN={len(fn):2d}   "
          f"(all-50 OOF-TPR={ALOFO_SHIP[m]['res']['oof_tpr']:.3f}, ship=mode)\n   cfg={cfg}")

_ABASE = 'velocity_weight'
print("\n" + "-" * 90)
print(f"Disagreements vs baseline [{_ABASE}] (falls caught by exactly one):")
for m in LOFO_METHODS:
    if m == _ABASE:
        continue
    base_only = sorted(_alofo_summary[_ABASE]['caught'] - _alofo_summary[m]['caught'])
    meth_only = sorted(_alofo_summary[m]['caught'] - _alofo_summary[_ABASE]['caught'])
    print(f"  {_ABASE}  vs  {m}:")
    print(f"      base-only (base catches, other misses): {base_only}")
    print(f"      {m}-only (other catches, base misses):   {meth_only}")

# Visual head-to-head (baseline vs the full triple) reusing the existing report_tpfn / report_fp plots --
# the SAME two diagrams the LOFO head-to-head cell renders. Guarded so a plotting-backend issue can't break
# the text comparison above.
try:
    _aother = 'velocity_weight+accel_weight+clf_weight'
    if _aother in ALOFO_SHIP:
        _ares = compare_pair(_ABASE, _as_top_alofo(alofo_shipped_cfg(_ABASE)), None,
                             _aother, _as_top_alofo(alofo_shipped_cfg(_aother)), None)
        report_tpfn(_ares, _ABASE, None, 'green', _aother, None, 'purple')
        report_fp(_ares, _ABASE, None, 'green', _aother, None, 'purple')
except Exception as _e:
    print(f"\n[plot skipped: {type(_e).__name__}: {_e}]  (text comparison above is unaffected)")


# ----------------------------------------------------------------------------

# Cell 44
# ===== SECTION (A-LOFO §6): two-metric OOF comparison toolkit — MIRRORS §26 (oof_compare_toolkit) — prereqs: A-LOFO §2 =====
# The Accuracy-objective mirror of the §26 toolkit: ranks the composable token methods with the two
# CO-PRIMARY metrics from evaluation_protocol.md, all at ONE operating point fixed in advance:
#   Metric 1  Sensitivity -- OOF leave-one-fall-out catch rate (run_alofo), single-method Wilson CI
#             (_wilson), PAIRED-bootstrap dTPR CI for A/B (one resample of the falls applied to BOTH;
#             CI excludes 0 => significant).  [evaluation_protocol.md §4]
#   Metric 2  Earliness @ the matched operating point -- median lead, compared PAIRED on the intersection
#             of falls BOTH methods catch, via Wilcoxon signed-rank + paired-bootstrap median-dlead CI. [§5]
# Dominance only if A is >= B on BOTH axes within CIs; otherwise a trade-off is surfaced (§6). Every number
# is out-of-fold -- the in-sample TP/FP/FN in A-LOFO §5 are diagnostics only.
#
# DIFFERENCE FROM §26 (the only one): the operating point is "anomaly_thr = argmax in-fold Accuracy" instead
# of "anomaly_thr calibrated to <=B FP clusters". So there is NO budget parameter -- ACOMP has no *_BUDGET.
# The paired-bootstrap / Wilcoxon / verdict logic is reused UNCHANGED (only the *_alofo cache is swapped in),
# so §6's verdicts are read exactly as §26's.
# PARITY NOTE: §26 is PARKED in the notebook; this mirror is ACTIVE so the Accuracy path produces numbers.
from scipy.stats import wilcoxon

# --- design choices FIXED IN ADVANCE (evaluation_protocol.md §0/§2.1); set here, never per comparison ---
ACOMP_GAP       = LOFO_GAP   # prediction_gap (frames) -- the shipped LOFO gap (same as §26's COMP_GAP)
ACOMP_NBOOT     = 2000       # bootstrap replicates
ACOMP_SEED      = 0          # RNG seed so every CI reproduces exactly
ACOMP_MIN_PAIRS = 6          # min intersection size to trust a Wilcoxon p / count the lead axis in the verdict
ACOMP_FRAME_DT  = 0.1        # s per frame (10 fps): lead frames -> seconds

# Distinct methods to characterize (each run through A-LOFO ONCE, cached). accel_gate intentionally excluded.
ACOMPARE_METHODS = [
    'drop',
    'velocity_weight',
    'velocity_weight+accel_extrapolation',
    'velocity_weight+accel_weight',
    'velocity_weight+clf_weight',
    'velocity_weight+accel_weight+clf_weight',
    'accel_weight',
    'clf_weight',
]
# Comparison pairs grouped by question. Each (A, B) asks "is A better than B?".  [same grouping as §26]
ACOMPARE_PAIRS = [
    ("Anchor + token marginals (vs velocity_weight)", [
        ('velocity_weight', 'drop'),
        ('velocity_weight+accel_weight', 'velocity_weight'),
        ('velocity_weight+clf_weight', 'velocity_weight'),
        ('velocity_weight+accel_extrapolation', 'velocity_weight'),
    ]),
    ("Standalone weights vs the raw-drop base", [
        ('accel_weight', 'drop'),
        ('clf_weight', 'drop'),
    ]),
    ("Stacking (the full triple)", [
        ('velocity_weight+accel_weight+clf_weight', 'velocity_weight+accel_weight'),
        ('velocity_weight+accel_weight+clf_weight', 'velocity_weight+clf_weight'),
        ('velocity_weight+accel_weight+clf_weight', 'velocity_weight'),
    ]),
    ("Cross-channel", [
        ('velocity_weight+accel_weight', 'velocity_weight+clf_weight'),
        ('velocity_weight+accel_extrapolation', 'velocity_weight+accel_weight'),
    ]),
]
# Methods to skip on a slow session (drops the method AND any pair using it). The triple's grid is
# ~1875 knob-combos x 50 folds (~25x bare velocity_weight). e.g. {'velocity_weight+accel_weight+clf_weight'}.
ACOMPARE_SKIP = set()

# ALOFO_CACHE + alofo_cached live in A-LOFO §2 (shared with the shipping cell so the heavy run computes
# once). Do NOT re-init ALOFO_CACHE here -- it would wipe A-LOFO §4's cached results.

def _apct_ci(samples, lo=2.5, hi=97.5):
    return (float(np.percentile(samples, lo)), float(np.percentile(samples, hi)))

def apaired_delta_tpr(rA, rB, n_boot=ACOMP_NBOOT, seed=ACOMP_SEED):
    """Metric 1 (A/B): paired-bootstrap CI on dTPR = TPR_A - TPR_B over ALL falls (a miss is a real 0).
    One resample of the falls applied to BOTH methods per replicate (evaluation_protocol.md §4).
    Mirrors §26's paired_delta_tpr; the budget assert becomes an OBJECTIVE assert."""
    assert rA['gap'] == rB['gap'], "compare at the SAME gap"
    assert rA.get('objective') == rB.get('objective') == 'accuracy', \
        "this toolkit compares two ACCURACY-objective runs (use A-LOFO §8 to cross objectives)"
    assert set(rA['per_fall']) == set(rB['per_fall']), "dTPR needs both methods scored on the same fall set"
    keys = sorted(rA['per_fall'])
    cA = np.array([1.0 if rA['per_fall'][k]['caught'] else 0.0 for k in keys])
    cB = np.array([1.0 if rB['per_fall'][k]['caught'] else 0.0 for k in keys])
    n = len(keys)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)                 # ONE resample -> both methods
        boot[b] = cA[idx].mean() - cB[idx].mean()
    return dict(dtpr=float(cA.mean() - cB.mean()), ci=_apct_ci(boot), n=n)

def apaired_lead(rA, rB, n_boot=ACOMP_NBOOT, seed=ACOMP_SEED, min_pairs=ACOMP_MIN_PAIRS):
    """Metric 2 (A/B): on the intersection of falls BOTH catch (finite leads), d = lead_A - lead_B (frames;
    +ve => A earlier). Wilcoxon signed-rank p + paired-bootstrap CI on the median d (§5).
    Mirrors §26's paired_lead verbatim."""
    pf_a, pf_b = rA['per_fall'], rB['per_fall']
    keys = sorted(k for k in pf_a
                  if pf_a[k]['caught'] and pf_b[k]['caught']
                  and np.isfinite(pf_a[k]['lead']) and np.isfinite(pf_b[k]['lead']))
    d = np.array([pf_a[k]['lead'] - pf_b[k]['lead'] for k in keys], dtype=float)
    n = len(d)
    if n == 0:
        return dict(med=float('nan'), ci=(float('nan'), float('nan')), p=float('nan'), n=0)
    med = float(np.median(d))
    if n < min_pairs:                       # too few pairs for a meaningful p; the CI is the finding
        p = float('nan')
    elif np.allclose(d, 0.0):               # no difference -> Wilcoxon undefined
        p = 1.0
    else:
        try:
            p = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)
        except ValueError:
            p = float('nan')
    if n < 2:                               # single pair -> no interval
        return dict(med=med, ci=(float('nan'), float('nan')), p=p, n=n)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = np.median(d[idx])
    return dict(med=med, ci=_apct_ci(boot), p=p, n=n)

def _aaxis(ci):
    """CI sign vs 0: 'A' if strictly >0, 'B' if strictly <0, else 'tie' (contains 0 or nan)."""
    lo, hi = ci
    if lo != lo or hi != hi:
        return 'tie'
    if lo > 0: return 'A'
    if hi < 0: return 'B'
    return 'tie'

def averdict(tpr_axis, lead_axis):
    """3x3 dominance table (delta = A - B). A dominates iff it wins >=1 axis and is not the loser on the
    other; opposite wins => trade-off; both tie => inconclusive (evaluation_protocol.md §6)."""
    pair = (tpr_axis, lead_axis)
    if pair in {('A', 'A'), ('A', 'tie'), ('tie', 'A')}: return "A dominates (>= on both axes within CIs)"
    if pair in {('B', 'B'), ('B', 'tie'), ('tie', 'B')}: return "B dominates (>= on both axes within CIs)"
    if pair in {('A', 'B'), ('B', 'A')}:                 return "TRADE-OFF (one more sensitive, the other earlier)"
    return "inconclusive (CIs contain 0 on both axes)"

def _aci(ci, fmt='.3f'):
    return f"[{ci[0]:{fmt}}, {ci[1]:{fmt}}]"

def amethod_headline(method, gap=ACOMP_GAP, verbose=True):
    """Single-method Metric-1 headline + median lead (OOF only). Mirrors §26's method_headline."""
    r = alofo_cached(method, gap, verbose=verbose)
    leads = np.array(r['leads'], dtype=float)
    mf = float(np.median(leads)) if len(leads) else float('nan')
    return dict(method=r['method'], oof_tpr=r['oof_tpr'], ncaught=r['ncaught'], n=r['n'],
                wilson=r['wilson'], med_lead_f=mf, med_lead_s=mf * ACOMP_FRAME_DT, n_lead=len(leads))

def acompare_oof(mA, mB, gap=ACOMP_GAP, n_boot=ACOMP_NBOOT, seed=ACOMP_SEED):
    """Print the two-metric A/B block (evaluation_protocol.md §6/§7) and return the numbers.
    A = first method, B = second; +dTPR => A more sensitive, +dlead => A fires earlier.
    Mirrors §26's compare_oof; the budget line becomes the objective line."""
    rA = alofo_cached(mA, gap)
    rB = alofo_cached(mB, gap)
    dt = apaired_delta_tpr(rA, rB, n_boot, seed)
    dl = apaired_lead(rA, rB, n_boot, seed)
    print("=" * 104)
    print(f"A = {rA['method']}")
    print(f"B = {rB['method']}        (gap={gap}, objective=ACCURACY, OOF leave-one-fall-out)")
    print("-" * 104)
    for tag, r in (('A', rA), ('B', rB)):
        lead = np.array(r['leads'], float); mf = float(np.median(lead)) if len(lead) else float('nan')
        print(f"  [{tag}] OOF-TPR={r['oof_tpr']:.3f} ({r['ncaught']}/{r['n']})  Wilson95% {_aci(r['wilson'])}   "
              f"median lead={mf:.1f} fr ({mf * ACOMP_FRAME_DT:.2f} s, n={len(lead)})")
    print("-" * 104)
    sig1 = 'SIGNIFICANT' if _aaxis(dt['ci']) != 'tie' else 'n.s. (CI contains 0)'
    print(f"  Metric 1  dTPR (A-B) = {dt['dtpr']:+.3f}   paired-bootstrap 95% CI {_aci(dt['ci'])}   {sig1}   [n={dt['n']} falls]")
    pstr = f"Wilcoxon p={dl['p']:.3f}" if dl['p'] == dl['p'] else "Wilcoxon p=n/a"
    note = "" if dl['n'] >= ACOMP_MIN_PAIRS else f"  (n<{ACOMP_MIN_PAIRS}: not counted in verdict; CI is the finding)"
    print(f"  Metric 2  median dlead (A-B) = {dl['med']:+.1f} fr ({dl['med'] * ACOMP_FRAME_DT:+.2f} s)   "
          f"paired-bootstrap 95% CI {_aci(dl['ci'], '.1f')} fr   {pstr}   [intersection n={dl['n']}]{note}")
    tpr_axis = _aaxis(dt['ci'])
    lead_axis = _aaxis(dl['ci']) if dl['n'] >= ACOMP_MIN_PAIRS else 'tie'
    print(f"  VERDICT: {averdict(tpr_axis, lead_axis)}")
    print("=" * 104)
    return dict(A=rA['method'], B=rB['method'], dtpr=dt, dlead=dl, tpr_axis=tpr_axis, lead_axis=lead_axis)

_anpairs = sum(len(p) for _, p in ACOMPARE_PAIRS)
print("[A-LOFO §6] two-metric OOF toolkit ready (alofo_cached, apaired_delta_tpr, apaired_lead, averdict, "
      "acompare_oof).")
print(f"  operating point: objective=ACCURACY (no FP budget), gap={ACOMP_GAP}, seed={ACOMP_SEED}, n_boot={ACOMP_NBOOT}")
print(f"  {len(ACOMPARE_METHODS)} methods (skip={sorted(ACOMPARE_SKIP) or 'none'}), {_anpairs} comparison pairs.")
print("  NOTE: the triple velocity_weight+accel_weight+clf_weight is ~25x bare velocity_weight; full roster")
print("        ~ several minutes on Colab. Add heavy methods to ACOMPARE_SKIP to trim.")


# ----------------------------------------------------------------------------

# Cell 45
# ===== SECTION (A-LOFO §7): OOF single-method headline table + pairwise blocks — MIRRORS §27 (oof_single_method_table) — prereqs: A-LOFO §6 =====
# Runs each roster method through A-LOFO ONCE (fills ALOFO_CACHE) and prints the evaluation_protocol.md §7
# reporting template. THESE ARE THE HONEST OUT-OF-FOLD HEADLINE NUMBERS for the Accuracy objective (the
# in-sample all-50 TP/FP/FN in A-LOFO §5 are diagnostics only). First run is several minutes (the triple
# dominates cost). Then the §26-style pairwise dominance blocks are printed for every ACOMPARE_PAIRS entry --
# the piece §26/§27 define but never execute, so the Accuracy path gets the full comparison.
print("=" * 104)
print(f"A-LOFO OOF single-method headline  |  objective=ACCURACY (no FP budget), gap={ACOMP_GAP}, seed={ACOMP_SEED}")
print("  knobs selected leave-one-fall-out; anomaly threshold = argmax in-fold ACCURACY per fold (not swept); "
      "Wilson = analytic CI of the OOF catch rate.")
print("=" * 104)
print(f"  {'method':<42s} {'OOF-TPR':>8s} {'caught':>8s}  {'Wilson 95% CI':>18s}  {'med lead (s)':>14s}")
print("-" * 104)
_ahead = {}
for m in ACOMPARE_METHODS:
    if m in ACOMPARE_SKIP:
        print(f"  {m:<42s}   [skipped — in ACOMPARE_SKIP]")
        continue
    h = amethod_headline(m, verbose=True)
    _ahead[canonical_method(m)] = h
    print(f"  {h['method']:<42s} {h['oof_tpr']:>8.3f} {h['ncaught']:>4d}/{h['n']:<3d}  "
          f"{_aci(h['wilson']):>18s}  {h['med_lead_s']:>8.2f} (n={h['n_lead']})")
print("-" * 104)
print("Honesty conditions (evaluation_protocol.md §7): objective fixed in advance; all knobs out-of-fold;")
print("threshold selected per fold on TRAIN falls only; RNG seed fixed. At ~50 falls the CI is wide — the CI")
print("is the finding. CAVEAT: standalone accel_weight / clf_weight ride raw-drop candidates (no velocity")
print("earliness) => not apples-to-apples with the velocity_weight rows.")

# --- pairwise dominance blocks (the §26 machinery, actually executed) ---
ALOFO_PAIR_RESULTS = {}
for _group, _pairs in ACOMPARE_PAIRS:
    _usable = [(a, b) for a, b in _pairs if a not in ACOMPARE_SKIP and b not in ACOMPARE_SKIP]
    _dropped = [(a, b) for a, b in _pairs if (a, b) not in _usable]
    print("\n" + "#" * 104)
    print(f"###  {_group}   ({len(_usable)} pair(s)"
          + (f"; {len(_dropped)} skipped: {_dropped}" if _dropped else "") + ")")
    print("#" * 104)
    for _a, _b in _usable:
        ALOFO_PAIR_RESULTS[(canonical_method(_a), canonical_method(_b))] = acompare_oof(_a, _b)

print("\n" + "=" * 104)
print(f"[A-LOFO §7] {len(ALOFO_PAIR_RESULTS)} pairwise blocks computed "
      f"(cached in ALOFO_PAIR_RESULTS keyed by (canonical A, canonical B)).")
_awins = collections.Counter(v['tpr_axis'] for v in ALOFO_PAIR_RESULTS.values())
print(f"  Metric-1 axis tally across pairs: A-wins={_awins['A']}  B-wins={_awins['B']}  ties={_awins['tie']}")
print("  A 'tie' on both axes is the expected default at n=50 falls -- read the CIs, not the verdict labels.")
print("=" * 104)


# ----------------------------------------------------------------------------

# Cell 46
# ===== SECTION (A-LOFO §8): cross-objective comparison — FP-budget LOFO vs ACCURACY LOFO — prereqs: LOFO run cell + A-LOFO §4 (+ §6 for the paired CIs) =====
# NEW (no original counterpart): the two objectives run over the IDENTICAL leave-one-fall-out folding, the
# identical knob grid and the identical held-out scoring path, so every difference below is attributable to
# the selection objective ALONE. Falls are paired by hit-ground frame, so the bootstrap is paired.
#   A = FP-budget LOFO (LOFO_SHIP):  anomaly_thr := left edge of the FP<=LOFO_BUDGET plateau  [CONSTRAINT]
#   B = Accuracy  LOFO (ALOFO_SHIP): anomaly_thr := argmax in-fold Accuracy                   [OBJECTIVE]
# Reuses §6's paired-bootstrap / Wilcoxon machinery (via _xobj_paired, which is apaired_* with the
# same-objective assert lifted) and the LOFO head-to-head cell's diagrams (compare_pair/report_tpfn/report_fp).
calc = compute_metric_early_predict(prediction_gap=LOFO_GAP, lower_bound=5)   # global, used by run_config
prediction_gap = LOFO_GAP                                                    # global, used by report_tpfn


def _xobj_paired(rA, rB, n_boot=ACOMP_NBOOT, seed=ACOMP_SEED):
    """Paired dTPR + dlead between runs of DIFFERENT objectives (same folding, same fall set).
    Identical math to §6's apaired_delta_tpr / apaired_lead -- only the same-objective assert is lifted."""
    assert rA['gap'] == rB['gap'], "compare at the SAME gap"
    assert set(rA['per_fall']) == set(rB['per_fall']), "pairing needs the same fall set"
    keys = sorted(rA['per_fall'])
    cA = np.array([1.0 if rA['per_fall'][k]['caught'] else 0.0 for k in keys])
    cB = np.array([1.0 if rB['per_fall'][k]['caught'] else 0.0 for k in keys])
    n = len(keys)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)                  # ONE resample -> both objectives
        boot[b] = cA[idx].mean() - cB[idx].mean()
    dt = dict(dtpr=float(cA.mean() - cB.mean()), ci=_apct_ci(boot), n=n)
    pf_a, pf_b = rA['per_fall'], rB['per_fall']
    ik = sorted(k for k in pf_a
                if pf_a[k]['caught'] and pf_b[k]['caught']
                and np.isfinite(pf_a[k]['lead']) and np.isfinite(pf_b[k]['lead']))
    d = np.array([pf_a[k]['lead'] - pf_b[k]['lead'] for k in ik], dtype=float)
    if len(d) == 0:
        dl = dict(med=float('nan'), ci=(float('nan'), float('nan')), p=float('nan'), n=0)
    else:
        med = float(np.median(d))
        if len(d) < ACOMP_MIN_PAIRS:      p = float('nan')
        elif np.allclose(d, 0.0):         p = 1.0
        else:
            try:    p = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)
            except ValueError: p = float('nan')
        if len(d) < 2:
            dl = dict(med=med, ci=(float('nan'), float('nan')), p=p, n=len(d))
        else:
            rng2 = np.random.default_rng(seed)
            bt = np.empty(n_boot)
            for b in range(n_boot):
                bt[b] = np.median(d[rng2.integers(0, len(d), len(d))])
            dl = dict(med=med, ci=_apct_ci(bt), p=p, n=len(d))
    return dt, dl


print("=" * 118)
print(f"A-LOFO §8  cross-objective comparison  |  gap={LOFO_GAP}; IDENTICAL leave-one-fall-out folding, knob grid")
print(f"  A = FP-budget LOFO : thr := left edge of FP<={LOFO_BUDGET} plateau; winner by (TPR, lead, thr, -scale)")
print("  B = Accuracy  LOFO : thr := argmax Accuracy;                      winner by (ACC, lead, thr, -scale)")
print("  BOTH resolve a tied threshold to the LEFT EDGE of the top plateau (shared convention), so any")
print("  difference below is the OBJECTIVE, not the tie-break.")
print("=" * 118)
print(f"  {'method':<40s} {'A TPR':>7s} {'B TPR':>7s} {'dTPR':>7s} {'dTPR 95% CI':>18s} "
      f"{'A lead':>7s} {'B lead':>7s} {'agree':>7s}")
print("-" * 118)
ALOFO_XOBJ = {}
for _m in LOFO_METHODS:
    _ra, _rb = LOFO_SHIP[_m]['res'], ALOFO_SHIP[_m]['res']
    _dt, _dl = _xobj_paired(_ra, _rb)
    _la = np.median(_ra['leads']) if _ra['leads'] else float('nan')
    _lb = np.median(_rb['leads']) if _rb['leads'] else float('nan')
    _same = sum(1 for F in _ra['per_fall']
                if _ra['per_fall'][F]['caught'] == _rb['per_fall'][F]['caught'])
    ALOFO_XOBJ[_m] = dict(dtpr=_dt, dlead=_dl, agree=_same, n=_ra['n'])
    print(f"  {_m:<40s} {_ra['oof_tpr']:>7.3f} {_rb['oof_tpr']:>7.3f} {_dt['dtpr']:>+7.3f} "
          f"{_aci(_dt['ci']):>18s} {_la:>7.1f} {_lb:>7.1f} {_same:>4d}/{_ra['n']:<2d}")
print("-" * 118)
print("Both TPR columns are OOF over the SAME 50 leave-one-fall-out folds => directly comparable; dTPR = A-B")
print("  with a PAIRED bootstrap CI (CI excluding 0 => the objective change moved sensitivity significantly).")
print("  'agree' = falls on which the two objectives make the same caught/missed call.")
print("  B trades the hard FP<=3 wall for a soft (TP-FP) penalty, so it generally catches more falls at more")
print("  false alarms -- ALWAYS read it against the shipped block-FP printed in A-LOFO §4.")

# --- per-method detail blocks: full two-metric readout + shipped configs side by side ---
for _m in LOFO_METHODS:
    _x = ALOFO_XOBJ[_m]
    _dt, _dl = _x['dtpr'], _x['dlead']
    print("\n" + "=" * 118)
    print(f"[{_m}]   A = FP-budget LOFO   vs   B = Accuracy LOFO   (paired on {_x['n']} falls)")
    print("-" * 118)
    print(f"  A shipped cfg = {LOFO_SHIP[_m]['ship_cfg']}")
    print(f"  B shipped cfg = {ALOFO_SHIP[_m]['ship_cfg']}")
    print(f"  B shipped on all 50: Acc={ALOFO_SHIP[_m]['ship_acc']:.4f}  TP={ALOFO_SHIP[_m]['ship_tp']}  "
          f"block-FP={ALOFO_SHIP[_m]['ship_fp']}/{ALOFO_NB}  (TP-FP)="
          f"{ALOFO_SHIP[_m]['ship_tp'] - ALOFO_SHIP[_m]['ship_fp']}")
    _sig = 'SIGNIFICANT' if _aaxis(_dt['ci']) != 'tie' else 'n.s. (CI contains 0)'
    print(f"  Metric 1  dTPR (A-B) = {_dt['dtpr']:+.3f}   paired-bootstrap 95% CI {_aci(_dt['ci'])}   {_sig}")
    _ps = f"Wilcoxon p={_dl['p']:.3f}" if _dl['p'] == _dl['p'] else "Wilcoxon p=n/a"
    _nt = "" if _dl['n'] >= ACOMP_MIN_PAIRS else f"  (n<{ACOMP_MIN_PAIRS}: CI is the finding)"
    print(f"  Metric 2  median dlead (A-B) = {_dl['med']:+.1f} fr "
          f"({_dl['med'] * ACOMP_FRAME_DT:+.2f} s)   95% CI {_aci(_dl['ci'], '.1f')} fr   {_ps}   "
          f"[intersection n={_dl['n']}]{_nt}")
    _ta = _aaxis(_dt['ci'])
    _la2 = _aaxis(_dl['ci']) if _dl['n'] >= ACOMP_MIN_PAIRS else 'tie'
    print(f"  VERDICT: {averdict(_ta, _la2)}")
    _ao = sorted(F for F in LOFO_SHIP[_m]['res']['per_fall']
                 if LOFO_SHIP[_m]['res']['per_fall'][F]['caught']
                 and not ALOFO_SHIP[_m]['res']['per_fall'][F]['caught'])
    _bo = sorted(F for F in LOFO_SHIP[_m]['res']['per_fall']
                 if ALOFO_SHIP[_m]['res']['per_fall'][F]['caught']
                 and not LOFO_SHIP[_m]['res']['per_fall'][F]['caught'])
    print(f"  OOF disagreements: A-only (budget catches, accuracy misses) n={len(_ao)} -> {_ao}")
    print(f"                     B-only (accuracy catches, budget misses) n={len(_bo)} -> {_bo}")
print("=" * 118)

# --- the SAME two diagrams the LOFO head-to-head cell renders, now across OBJECTIVES for the baseline
# --- method: which falls / FP clusters each objective's shipped config catches. Guarded like the original.
try:
    _xm = 'velocity_weight'
    if _xm in LOFO_SHIP and _xm in ALOFO_SHIP:
        _xres = compare_pair(f'budgetLOFO[{_xm}]', _as_top_alofo(LOFO_SHIP[_xm]['ship_cfg']), None,
                             f'accLOFO[{_xm}]',    _as_top_alofo(ALOFO_SHIP[_xm]['ship_cfg']), None)
        report_tpfn(_xres, f'budgetLOFO[{_xm}]', None, 'green', f'accLOFO[{_xm}]', None, 'purple')
        report_fp(_xres, f'budgetLOFO[{_xm}]', None, 'green', f'accLOFO[{_xm}]', None, 'purple')
except Exception as _e:
    print(f"\n[plot skipped: {type(_e).__name__}: {_e}]  (text comparison above is unaffected)")

print("\n[A-LOFO §8] cross-objective comparison done (ALOFO_XOBJ keyed by method).")
print("  The 8-stage Accuracy mirror is complete: §1 selector, §2 cross-check+cache, §3 shipping, §4 run,")
print("  §5 head-to-head+diagrams, §6 two-metric toolkit, §7 headline table+pairwise blocks, §8 cross-objective.")


# ----------------------------------------------------------------------------

# Cell 47
# # ===== SECTION: LOFO head-to-head comparison — prereqs: LOFO arbitration cell =====
# # Each method's LOFO-SHIPPED config (gap=2) evaluated over all 50 DS2 falls, compared head-to-head vs the
# # velocity_weight baseline (which falls each catches; FP; disagreement sets) -- the LOFO analogue of the
# # F1/F2 comparison cells. NOTE: per-method TP/FP/FN HERE are IN-SAMPLE over all 50 (diagnostic only); the
# # honest generalization number is the DEV OOF-TPR printed by the arbitration cell.
# calc = compute_metric_early_predict(prediction_gap=LOFO_GAP, lower_bound=5)   # global, used by run_config
# prediction_gap = LOFO_GAP

# def lofo_shipped_cfg(method):
#     return LOFO_SHIP[method]['ship_cfg']

# def _as_top(cfg):
#     """Wrap a single shipped cfg into compare_pair's {'F1':[cfg],'F2':[cfg]} structure (F1==F2 here)."""
#     return {'F1': [cfg], 'F2': [cfg]}

# _allg = sorted(int(f) for f in gt_start_falls)
# print("=" * 90)
# print(f"LOFO SHIPPED configs -- head-to-head (gap={LOFO_GAP}). Per-method TP/FP/FN are IN-SAMPLE over all 50 (diagnostic);")
# print("the honest number is the all-50 OOF-TPR from the shipping cell.")
# print("=" * 90)
# _lofo_summary = {}
# for m in LOFO_METHODS:
#     cfg = lofo_shipped_cfg(m)
#     dets, tp, fp, fn = run_config(HVRAE_loss_history, cfg)
#     caught = set(int(_allg[t]) for t in tp)
#     _lofo_summary[m] = dict(cfg=cfg, caught=caught, tp=len(tp), fp=len(fp), fn=len(fn))
#     print(f"\n[{m}]  TP={len(tp):2d}  FP={len(fp):2d}  FN={len(fn):2d}   "
#           f"(all-50 OOF-TPR={LOFO_SHIP[m]['res']['oof_tpr']:.3f}, ship=mode)\n   cfg={cfg}")

# _BASE = 'velocity_weight'
# print("\n" + "-" * 90)
# print(f"Disagreements vs baseline [{_BASE}] (falls caught by exactly one):")
# for m in LOFO_METHODS:
#     if m == _BASE:
#         continue
#     base_only = sorted(_lofo_summary[_BASE]['caught'] - _lofo_summary[m]['caught'])
#     meth_only = sorted(_lofo_summary[m]['caught'] - _lofo_summary[_BASE]['caught'])
#     print(f"  {_BASE}  vs  {m}:")
#     print(f"      base-only (base catches, other misses): {base_only}")
#     print(f"      {m}-only (other catches, base misses):   {meth_only}")

# # Visual head-to-head (baseline vs the full triple) reusing the existing report_tpfn / report_fp plots.
# # Guarded so a plotting-backend issue can't break the text comparison above.
# try:
#     _other = 'velocity_weight+accel_weight+clf_weight'
#     if _other in LOFO_SHIP:
#         _res = compare_pair(_BASE, _as_top(lofo_shipped_cfg(_BASE)), None,
#                             _other, _as_top(lofo_shipped_cfg(_other)), None)
#         report_tpfn(_res, _BASE, None, 'green', _other, None, 'purple')
#         report_fp(_res, _BASE, None, 'green', _other, None, 'purple')
# except Exception as _e:
#     print(f"\n[plot skipped: {type(_e).__name__}: {_e}]  (text comparison above is unaffected)")


# ----------------------------------------------------------------------------

# Cell 48
# ===== SECTION (§29): confusion-matrix evaluation (block-FP + causal-TP; two flows × four parsimony policies) — prereqs: SETUP + clf classifier (Cell 33) + LOFO selector/shipping (Cells 34-35) =====
# A per-group confusion-matrix select/test that REUSES the shared StratifiedGroupKFold(10) partition from
# Cell 33 (CLF_FOLDS/fold_of) -- never re-splits. Each held-out fold contributes TP/FN from ITS fall groups
# (causal window [F-EVAL_LB, F-EVAL_GAP]) and FP/TN from ITS normal L=50 blocks (a block is FP iff >=1 of its
# patterns fires). Selection runs on the other 9 folds; the chosen (knob, anomaly_thr) is applied to the
# held-out fold; pooling all 10 held-out folds gives ONE OOF confusion matrix per (flow, policy).
#
# TWO flows differ only in the config-selection SCORE: Flow A maximizes Accuracy, Flow B maximizes F1.
# Accuracy here is near-degenerate (huge constant TN ~1130), so a vast number of configs TIE on the train
# score -- the tie-break does almost all the work. We therefore also sweep FOUR PARSIMONY POLICIES that
# decide WHICH config to keep among (near-)ties; the selection key is (score, parsimony, threshold) -- the
# parsimony term comes BEFORE the threshold (the old key buried it last, so it never fired and richer grids
# overfit the train folds: a method scored below its own submethod).
# THRESHOLD TIE-BREAK -- SHARED CONVENTION: ties resolve to the LEFT EDGE of the top plateau (the smallest
# threshold attaining the best score), identical to lofo_calibrate (high->low scan) and alofo_calibrate. The
# score is flat over long threshold runs, so this rule -- not the score -- fixes the shipped operating point;
# the left edge is the SENSITIVE end (more falls caught, more false alarms). Changing it at one site only
# would make a config's win attributable to the tie-break instead of the config.
#   - 'n_active'    : fewest ACTIVE weight channels (scale>0 / scale_accel>0 / scale_clf>0), then total scale,
#                     then nonlinearity -> collapses a richer method to its submethod on ties.
#   - 'total_scale' : smallest summed weight first, then channel-count, then nonlinearity.
#   - 'none'        : no parsimony (key = (score, conservative-threshold)) -- the control ~= the old behavior.
#   - 'tol_1se'     : pick the SIMPLEST config (by n_active flavor) within ONE bootstrap standard error of the
#                     best train score -- the only policy that fights a config whose train win is STRICT (not a
#                     tie). NB: NONE of the four GUARANTEES nested monotonicity; they are biases against the
#                     overfit, and the §30 monotonicity check is the instrument that scores them.
# `power` (vel_power) is folded in: nonlin = power-1 only when scale>0 (inert when velocity is off), and a
# scale=0 winner has its power canonicalized to 1.0 (so behaviorally-identical configs don't split §31's MODE
# vote). centroidZ_thr is an OPERATING-POINT knob (like anomaly_thr) -> deliberately NOT a parsimony axis.
#
# DISTINCT from the LOFO cells 34-36 (leave-one-fall-out under an FP-cluster budget; no TN, no confusion
# matrix). Reused FOLDING-AGNOSTIC utilities only: lofo_knob_grid, lofo_scores, aggregate_mode, _wilson.
# Footgun: the causal-TP window uses the DETECTOR's lower_bound=5, NOT CLF_LOWER_BOUND=10.
# NOTE: standalone accel_weight / clf_weight ride RAW-DROP candidates (no velocity earliness), so they are
# NOT apples-to-apples with the velocity_weight curves; surfaced in §30/§31.

EVAL_GAP       = 2                                   # prediction_gap (frames) -- the shipped LOFO gap
EVAL_LB        = 5                                   # detector lower_bound; causal-TP window is [F-EVAL_LB, F-EVAL_GAP]
EVAL_THR_GRID  = _THR_GRID                           # reuse Cell 34's np.arange(0,10,0.1); calibrated thr snaps here
EVAL_METHODS   = ['velocity_weight', 'velocity_weight+accel_weight', 'velocity_weight+clf_weight',
                  'velocity_weight+accel_weight+clf_weight', 'accel_weight', 'clf_weight']
EVAL_BASELINE  = 'drop'                              # bare raw-drop curve on the ROC
EVAL_PARSIMONY = ['n_active', 'total_scale', 'none', 'tol_1se']   # config-selection tie-break policies (all reported)
EVAL_SEED      = 0                                   # bootstrap RNG seed (reproducible; per (method,flow,fold))
EVAL_BOOT      = 1000                                # bootstrap replicates for the tol_1se band
calc_eval      = compute_metric_early_predict(prediction_gap=EVAL_GAP, lower_bound=EVAL_LB)

# --- group metadata: REUSE Part A exports (CLF_FOLDS/fold_of/clf_groups/clf_block_is_normal); do NOT re-split ---
allF = np.array(sorted(int(x) for x in gt_start_falls))
assert (~clf_block_is_normal[clf_groups[allF]]).all(), "every GT fall must land in a fall group (not a normal block)"
normal_gids = [int(g) for g in range(len(clf_block_is_normal)) if clf_block_is_normal[g]]
# block_lo/hi: inclusive [min, max] pattern index per normal group, computed once via a single pass.
block_lo, block_hi = {}, {}
_order = np.argsort(clf_groups, kind='stable')                       # group patterns -> contiguous runs
_sg = clf_groups[_order]
_edges = np.r_[0, np.where(np.diff(_sg) != 0)[0] + 1, len(_sg)]
for _a, _b in zip(_edges[:-1], _edges[1:]):                          # one run = one group (groups are contiguous)
    _g = int(_sg[_a])
    if clf_block_is_normal[_g]:
        _idx = _order[_a:_b]
        block_lo[_g] = int(_idx.min()); block_hi[_g] = int(_idx.max())
fold_of_fall  = {int(F): int(fold_of[int(F)]) for F in allF}         # fall pattern F -> fold
fold_of_block = {g: int(fold_of[block_lo[g]]) for g in normal_gids}  # normal block g -> fold (whole-group)
nF, nB = len(allF), len(normal_gids)
# per-fold train/test index lists (method-independent: depend only on fold_of_*). Built once, reused by all.
EVAL_FOLDS = []
for _f in range(CLF_K):
    _trF = [F for F in allF        if fold_of_fall[int(F)] != _f]
    _trB = [g for g in normal_gids if fold_of_block[g]     != _f]
    _teF = [F for F in allF        if fold_of_fall[int(F)] == _f]
    _teB = [g for g in normal_gids if fold_of_block[g]     == _f]
    EVAL_FOLDS.append((_trF, _trB, _teF, _teB))
print(f"[§29] eval groups: {nF} fall groups, {nB} normal L=50 blocks; folds (StratifiedGroupKFold) = {CLF_K}")
print(f"      causal-TP window = [F-{EVAL_LB}, F-{EVAL_GAP}] (detector lower_bound); block-FP = >=1 flagged pattern")
print(f"      selection key = (score, parsimony, threshold); policies = {EVAL_PARSIMONY}")


def knob_flag_thr(scored):
    """Per-fall and per-block FLAG-THRESHOLDS from a knob's fold/threshold-independent (det, score) list:
    fall F is a TP at anomaly_thr T iff max score over dets in [F-EVAL_LB, F-EVAL_GAP] >= T; normal block g
    is an FP iff max score over dets in [block_lo, block_hi] >= T. Both windows INCLUSIVE (left-search on lo,
    right-search on hi) -- matches find_tpfpfn's `window_start <= det <= window_end` (mmpredict.py:1052-1054).
    Returns (fF, fB) dicts {F/g: max-score-or--inf}; the threshold sweep is then pure counting on these."""
    if len(scored):
        d = np.array([x[0] for x in scored]); s = np.array([x[1] for x in scored], dtype=float)
        o = np.argsort(d); d, s = d[o], s[o]
    else:
        d = np.array([], dtype=int); s = np.array([], dtype=float)
    def mx(lo, hi):                                                  # max score over dets in INCLUSIVE [lo, hi]
        a = np.searchsorted(d, lo, 'left'); b = np.searchsorted(d, hi, 'right')
        return float(s[a:b].max()) if b > a else -np.inf
    fF = {int(F): mx(int(F) - EVAL_LB, int(F) - EVAL_GAP) for F in allF}
    fB = {g: mx(block_lo[g], block_hi[g]) for g in normal_gids}
    return fF, fB


def cells_over_grid(fF, fB, F_subset, blk_subset, grid=EVAL_THR_GRID):
    """Vectorized confusion-matrix counts over the whole anomaly-thr `grid` for a subset of falls/blocks.
    #{flag >= T} = n - searchsorted(sort(flags), T, 'left'): side='left' is LOAD-BEARING (it counts
    flags STRICTLY LESS than T, so n - that = #{>= T}, matching detect_falls' `loss >= thr`; 'right' would
    give #{> T} and break the >= equivalence at ties). -inf flags (no det in window) never count at T>=0."""
    fv = np.sort(np.array([fF[int(F)] for F in F_subset], dtype=float)) if len(F_subset) else np.array([], float)
    bv = np.sort(np.array([fB[g]      for g in blk_subset], dtype=float)) if len(blk_subset) else np.array([], float)
    nf, nb = len(fv), len(bv)
    TP = nf - np.searchsorted(fv, grid, side='left')                 # falls flagged
    FP = nb - np.searchsorted(bv, grid, side='left')                 # normal blocks flagged
    FN = nf - TP
    TN = nb - FP
    return dict(TP=TP, FP=FP, FN=FN, TN=TN)


def flow_score(metric, tp, fp, fn, tn):
    """Scalar flow score: 'acc' -> (TP+TN)/N (a (TP-FP) proxy under the huge constant TN); 'f1' -> F1
    (TN-blind; the headline). F1 reuses fbeta (Cell 31) so it matches the vectorized form exactly."""
    if metric == 'acc':
        n = tp + fp + fn + tn
        return (tp + tn) / n if n else 0.0
    if metric == 'f1':
        return fbeta(tp, fp, fn, 1.0)
    raise ValueError(f"unknown flow metric {metric!r}")


def flow_score_grid(metric, cells):
    """Vectorized flow score from a cells dict of arrays (matches scalar flow_score). Used both for the
    EVAL_THR_GRID sweep and for the tol_1se bootstrap (where the arrays are over B resamples).
    F1 via P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R); BOTH 0/0 corners guarded to 0 (TP+FP==0 => P div0;
    TP==0 => P+R==0). Equals fbeta(tp,fp,fn,1.0) wherever the scalar is defined."""
    TP, FP, FN, TN = cells['TP'], cells['FP'], cells['FN'], cells['TN']
    if metric == 'acc':
        N = TP + FP + FN + TN
        return np.where(N > 0, (TP + TN) / np.where(N > 0, N, 1), 0.0)
    if metric == 'f1':
        with np.errstate(invalid='ignore', divide='ignore'):
            P = np.where((TP + FP) > 0, TP / (TP + FP), 0.0)
            R = np.where((TP + FN) > 0, TP / (TP + FN), 0.0)
            f1 = np.where((P + R) > 0, 2 * P * R / (P + R), 0.0)
        return np.where((TP == 0) | ((TP + FP) == 0), 0.0, f1)
    raise ValueError(f"unknown flow metric {metric!r}")


def eval_confusion(fF, fB, F_subset, blk_subset, T):
    """Scalar (TP, FP, FN, TN) at a single anomaly_thr T over a subset (the held-out fold). No
    gt_predict_frames immunity: on DS2 the pre-impact on-ground plateau is shorter than CLF_GUARD, so a
    normal block never contains an on-ground frame (asserted in Cell 33); and a det in a normal block is
    correctly an FP under block-labeling (which deliberately replaces find_tpfpfn's cluster-FP) regardless."""
    TP = sum(1 for F in F_subset if fF[int(F)] >= T)
    FP = sum(1 for g in blk_subset if fB[g] >= T)
    return TP, FP, len(F_subset) - TP, len(blk_subset) - FP


# --- parsimony (the config-complexity tie-break) ---
def _parsimony_axes(cfg):
    """Behavioral-complexity axes for a knob config (smaller = simpler). n_active = #active weight channels;
    total_scale = summed weight; nonlin = power-1 but ONLY when velocity is on (power is inert when scale=0).
    centroidZ_thr is an operating point, NOT complexity, so it is excluded."""
    s  = cfg.get('scale', 0.0); sa = cfg.get('scale_accel', 0.0); sc = cfg.get('scale_clf', 0.0)
    pw = cfg.get('power', 1.0)
    n_active    = int(s > 1e-9) + int(sa > 1e-9) + int(sc > 1e-9)
    total_scale = s + sa + sc
    nonlin      = (pw - 1.0) if s > 1e-9 else 0.0
    return (n_active, total_scale, nonlin)


def _parsimony_tuple(policy, axes):
    """Minimize-tuple for a policy. 'tol_1se' reuses the 'n_active' ordering (applied after the band filter)."""
    n_active, total_scale, nonlin = axes
    if policy == 'total_scale':
        return (total_scale, n_active, nonlin)
    return (n_active, total_scale, nonlin)              # 'n_active' and 'tol_1se'


def _canon_inert(cfg):
    """Canonicalize an inert knob: when velocity is off (scale=0) `power` does nothing, so pin it to 1.0 so
    behaviorally-identical winners don't split §31's MODE vote. Byte-identical detector behavior."""
    if cfg.get('scale', 0.0) <= 1e-9 and 'power' in cfg:
        cfg = dict(cfg); cfg['power'] = 1.0
    return cfg


# --- module-level caches so §30/§31 don't recompute the (expensive) sweeps ---
EVAL_CACHE       = {}   # (canonical_method, flow, policy) -> eval_select_test result
_EVAL_KNOB_CACHE = {}   # canonical_method -> [(cfg, parsimony_axes, fF, fB)]  (flow/fold/policy-INDEPENDENT; the costly part)
_EVAL_SUMM_CACHE = {}   # (canonical_method, flow) -> per-fold per-knob (best_train_score, conservative_T)
_METHOD_ID = {canonical_method(m): i for i, m in enumerate(EVAL_METHODS + [EVAL_BASELINE])}
_FLOW_ID   = {'acc': 0, 'f1': 1}


def _eval_per_knob(method):
    """Per-knob precompute over ALL falls/blocks: scored = lofo_scores(cfg, calc_eval) (the expensive
    detect_falls pass per knob), (fF, fB) = knob_flag_thr, parsimony axes. Cached by canonical_method because
    it is flow/fold/policy-INDEPENDENT -- so all flows & policies share ONE sweep of the ~1875-knob grid."""
    cmeth = canonical_method(method)
    if cmeth not in _EVAL_KNOB_CACHE:
        per_knob = []
        for cfg in lofo_knob_grid(method):
            fF, fB = knob_flag_thr(lofo_scores(cfg, calc_eval))
            per_knob.append((cfg, _parsimony_axes(cfg), fF, fB))
        _EVAL_KNOB_CACHE[cmeth] = per_knob
    return _EVAL_KNOB_CACHE[cmeth]


def _eval_fold_summaries(method, flow):
    """Per fold, per knob: (best train flow-score, plateau-LEFT-EDGE T). Cached by (cmeth, flow) so the grid
    sweep runs ONCE per (method, flow) and all four policies are cheap O(knobs) reductions over it.
    SHARED CONVENTION: ties resolve to the LEFT EDGE of the top plateau (smallest thr attaining the best
    score) -- the same rule as lofo_calibrate (high->low scan) and alofo_calibrate. The score is frequently
    FLAT over a range of adjacent thresholds, so this choice, not the score, decides the shipped operating
    point: the left edge is the SENSITIVE end (more falls caught, more false alarms). Mixing edges across
    protocols would make a config's win attributable to the tie-break rather than the config, so do not
    change one site without the others. Implemented via np.lexsort with a NEGATED secondary key
    (primary score, secondary -T) so [-1] = max score then SMALLEST tied T."""
    cmeth = canonical_method(method)
    key = (cmeth, flow)
    if key in _EVAL_SUMM_CACHE:
        return _EVAL_SUMM_CACHE[key]
    per_knob = _eval_per_knob(method)
    fold_summ = []
    for f in range(CLF_K):
        trF, trB, _, _ = EVAL_FOLDS[f]
        row = []
        for (_cfg, _axes, fF, fB) in per_knob:
            sc = flow_score_grid(flow, cells_over_grid(fF, fB, trF, trB))   # score over EVAL_THR_GRID
            bi = int(np.lexsort((-EVAL_THR_GRID, sc))[-1])                  # max score, then SMALLEST T (left edge)
            row.append((float(sc[bi]), float(EVAL_THR_GRID[bi])))
        fold_summ.append(row)
    _EVAL_SUMM_CACHE[key] = fold_summ
    return fold_summ


def _boot_se(fF, fB, train_F, train_blk, T, flow, rng, B=EVAL_BOOT):
    """Bootstrap standard error of a config's train flow-score at FIXED threshold T. Resample train falls and
    train blocks INDEPENDENTLY, with replacement (preserves the ~nF:nB imbalance; no spurious fall<->block
    pairing); recompute the score from the precomputed flag-thresholds (no detect_falls re-run). Metric-
    agnostic via flow_score_grid -> correctly tiny for the near-degenerate Accuracy, meaningful for F1."""
    ff = np.array([fF[int(F)] for F in train_F], dtype=float) >= T      # per train fall: TP at T?
    bb = np.array([fB[g]      for g in train_blk], dtype=float) >= T    # per train block: FP at T?
    nf, nb = len(ff), len(bb)
    if nf == 0 or nb == 0:
        return 0.0
    fi = rng.integers(0, nf, size=(B, nf)); bi = rng.integers(0, nb, size=(B, nb))
    tp = ff[fi].sum(axis=1); fp = bb[bi].sum(axis=1)
    sc = flow_score_grid(flow, dict(TP=tp, FP=fp, FN=nf - tp, TN=nb - fp))
    return float(sc.std())


def eval_select_test(method, flow, policy='none'):
    """OOF select/test over the 10 shared StratifiedGroupKFold folds for one (method, flow, policy).
    Per fold: select (knob, T) on the 9 TRAIN folds by the policy's rule, apply to the held-out fold via
    eval_confusion, accumulate. Pool all 10 held-out -> one OOF confusion matrix. Selection key is
    (score, parsimony, T) -- parsimony BEFORE threshold; the T term prefers the SMALLER threshold (the shared
    LEFT-EDGE-of-the-top-plateau convention, matching lofo_calibrate / alofo_calibrate / _eval_fold_summaries).
    'none' = (score, T) only. 'tol_1se' = simplest config
    (n_active flavor) within one bootstrap SE of the best train score. Degenerate fold (0 train falls) is ruled
    out by Cell 33's falls/fold>=1 assert. Returns the pooled cells + per-fold winners (power-canonicalized,
    so §31's aggregate_mode is stable). Cached by (cmeth, flow, policy)."""
    cmeth = canonical_method(method)
    key = (cmeth, flow, policy)
    if key in EVAL_CACHE:
        return EVAL_CACHE[key]
    per_knob = _eval_per_knob(method)                  # [(cfg, axes, fF, fB)]
    fold_summ = _eval_fold_summaries(method, flow)     # [fold][knob] = (best_sc, T)
    nk = len(per_knob)
    ptups = None
    if policy in ('n_active', 'total_scale', 'tol_1se'):
        ptups = [_parsimony_tuple(policy, per_knob[k][1]) for k in range(nk)]   # fold-independent
    TP = FP = FN = TN = 0
    winners = []
    for f in range(CLF_K):
        trF, trB, teF, teB = EVAL_FOLDS[f]
        summ = fold_summ[f]
        # SHARED CONVENTION: ties resolve to the LEFT EDGE of the top plateau (smallest thr attaining the
        # best score) -- summ[k][1] is already that per-knob left edge, and the cross-knob tie-break below
        # negates it so a tie between knobs also prefers the smaller threshold. Same rule as lofo_calibrate
        # (high->low scan) and alofo_calibrate; keep all sites in step.
        if policy == 'none':
            widx = max(range(nk), key=lambda k: (summ[k][0], -summ[k][1]))
        elif policy in ('n_active', 'total_scale'):
            widx = max(range(nk), key=lambda k: (summ[k][0], tuple(-x for x in ptups[k]), -summ[k][1]))
        else:                                          # tol_1se: simplest within 1 bootstrap SE of best
            best  = max(summ[k][0] for k in range(nk))
            b_idx = max(range(nk), key=lambda k: (summ[k][0], -summ[k][1]))     # the best config (for the SE)
            rng   = np.random.default_rng([EVAL_SEED, _METHOD_ID[cmeth], _FLOW_ID[flow], f])
            se    = _boot_se(per_knob[b_idx][2], per_knob[b_idx][3], trF, trB, summ[b_idx][1], flow, rng)
            elig  = [k for k in range(nk) if summ[k][0] >= best - se]
            widx  = min(elig, key=lambda k: (ptups[k], summ[k][1]))            # simplest, then LEFT-edge (smaller) T
        cfg, _axes, fF, fB = per_knob[widx]; T = summ[widx][1]
        tp, fp, fn, tn = eval_confusion(fF, fB, teF, teB, T)                    # apply to held-out fold
        TP += tp; FP += fp; FN += fn; TN += tn
        winners.append(dict(_canon_inert(cfg), anomaly_thr=round(T, 1)))
    res = dict(method=cmeth, flow=flow, policy=policy, TP=TP, FP=FP, FN=FN, TN=TN, winners=winners)
    EVAL_CACHE[key] = res
    return res


print("[§29] confusion-matrix eval toolkit ready (knob_flag_thr, cells_over_grid, flow_score[_grid], "
      "eval_confusion, eval_select_test[policy]). Cached by (canonical_method, flow, policy) in EVAL_CACHE.")

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------

# Cell 49
# ===== SECTION (§30): method comparison tables (two flows × four parsimony policies) — prereqs: §29 =====
# Pools each method's 10 held-out folds into one OOF confusion matrix per (flow, policy). Prints ONE table per
# parsimony policy. Per flow we report Accuracy, F1, and Recall=caught/nF with a 95% Wilson CI (the OOF
# catch-rate axis, reusing _wilson from Cell 34). HEADLINE per flow: Flow A's Accuracy, Flow B's F1; the
# off-diagonal (A:F1, B:Acc) is the free diagnostic. After each table, a token-subset MONOTONICITY CHECK flags
# any method whose OOF headline score is BELOW a nested submethod (impossible under ideal selection) and prints
# the signed gap -- this is the instrument that scores the policies (none of the four GUARANTEES monotonicity).
# Standalone accel_weight / clf_weight / drop ride raw-drop candidates (no velocity earliness) => NOT
# apples-to-apples with the velocity_weight rows, and NOT nested under velocity (excluded from the check).

def _rec_ci(tp):
    """Recall (caught/nF) + 95% Wilson CI over the falls (each fall tested exactly once -> a proportion)."""
    lo, hi = _wilson(tp, nF)
    return tp / nF, lo, hi

# nested pairs for the monotonicity check: (sub, super) where sub's tokens are a strict subset of super's,
# AND both contain velocity_weight (raw-drop-riding standalones are not nested under velocity).
_eval_all_methods = EVAL_METHODS + [EVAL_BASELINE]
_eval_toks = {m: parse_method(m) for m in _eval_all_methods}
_nested_pairs = [(a, b) for a in _eval_all_methods for b in _eval_all_methods
                 if a != b and 'velocity_weight' in _eval_toks[a] and _eval_toks[a] < _eval_toks[b]]

for _policy in EVAL_PARSIMONY:
    print("=" * 146)
    print(f"§30  confusion-matrix comparison  |  policy='{_policy}'  |  StratifiedGroupKFold({CLF_K}) OOF select/test, "
          f"gap={EVAL_GAP}, causal-TP [F-{EVAL_LB},F-{EVAL_GAP}], block-FP (L={CLF_BLOCK_L})")
    print("  Flow A selects per fold by ACCURACY; Flow B by F1. Selection key = (score, parsimony, threshold).")
    print("=" * 146)
    print(f"  {'method':<40s} {'A:Acc':>7s} {'A:F1':>6s} {'A:Recall[95% CI]':>20s}  "
          f"{'B:Acc':>7s} {'B:F1':>6s} {'B:Recall[95% CI]':>20s}   {'A TP/FP/FN/TN':>18s}  {'B TP/FP/FN/TN':>18s}")
    print("-" * 146)
    _scores = {}    # method -> (accA, f1A, accB, f1B) for the monotonicity check
    for _m in _eval_all_methods:
        rA = eval_select_test(_m, 'acc', _policy)
        rB = eval_select_test(_m, 'f1',  _policy)
        accA = flow_score('acc', rA['TP'], rA['FP'], rA['FN'], rA['TN'])
        f1A  = flow_score('f1',  rA['TP'], rA['FP'], rA['FN'], rA['TN'])
        accB = flow_score('acc', rB['TP'], rB['FP'], rB['FN'], rB['TN'])
        f1B  = flow_score('f1',  rB['TP'], rB['FP'], rB['FN'], rB['TN'])
        rcA, loA, hiA = _rec_ci(rA['TP']); rcB, loB, hiB = _rec_ci(rB['TP'])
        _scores[_m] = (accA, f1A, accB, f1B)
        _ciA = f"{rcA:.2f}[{loA:.2f}-{hiA:.2f}]"; _ciB = f"{rcB:.2f}[{loB:.2f}-{hiB:.2f}]"
        _cellsA = f"{rA['TP']}/{rA['FP']}/{rA['FN']}/{rA['TN']}"
        _cellsB = f"{rB['TP']}/{rB['FP']}/{rB['FN']}/{rB['TN']}"
        print(f"  {rA['method']:<40s} {accA:>7.4f} {f1A:>6.3f} {_ciA:>20s}  "
              f"{accB:>7.4f} {f1B:>6.3f} {_ciB:>20s}   {_cellsA:>18s}  {_cellsB:>18s}")
    print("-" * 146)
    # monotonicity check: super-method's OOF headline must be >= each nested sub-method's (A: Accuracy; B: F1)
    _viol = []
    for _sub, _sup in _nested_pairs:
        dA = _scores[canonical_method(_sup)][0] - _scores[canonical_method(_sub)][0]   # Flow A Accuracy gap
        dB = _scores[canonical_method(_sup)][3] - _scores[canonical_method(_sub)][3]   # Flow B F1 gap
        if dA < -1e-9 or dB < -1e-9:
            _viol.append(f"    {canonical_method(_sup)}  <  {canonical_method(_sub)}:  "
                         f"dAcc={dA:+.4f}  dF1={dB:+.4f}")
    if _viol:
        print(f"  MONOTONICITY VIOLATIONS (super < nested sub; policy='{_policy}'):")
        for _v in _viol: print(_v)
    else:
        print(f"  monotonicity OK: every nested super-method >= its sub-methods on both headline axes (policy='{_policy}').")
    print()

print("How to read: per policy, A:Acc and B:F1 are the headline columns (each flow's own score); Recall=caught/nF")
print("  with a Wilson CI is the catch-rate axis; A/B TP/FP/FN/TN are the raw pooled cells per flow. Accuracy ~")
print("  const+(TP-FP)/N (huge constant TN) => compressed near 100%, a (TP-FP) PROXY, not a headline. The")
print("  MONOTONICITY block is the policy diagnostic: a richer method scoring below its nested submethod = residual")
print("  selection overfit. NONE of the four policies GUARANTEES monotonicity (only hierarchical nested selection")
print("  would); compare which policy has the fewest/smallest violations. CAVEAT: standalone accel_weight/clf_weight/")
print("  drop ride raw-drop candidates (no velocity earliness) => not apples-to-apples with the velocity_weight rows.")

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------

# Cell 50
# ===== SECTION (§31): ROC overlay TPR-vs-FP-count (four policies × two flows = 8 figures) — prereqs: §29 =====
# Per (policy, flow): one figure overlaying 7 curves (the 6 EVAL_METHODS + bare 'drop'). For each method,
# freeze the non-threshold knobs to that (flow, policy)'s MODE shipped config (aggregate_mode over the per-fold
# winners -- "decide-in-OOF, run-on-all"; winners are power-canonicalized in §29 so scale=0 methods have a
# stable mode), then sweep anomaly_thr over EVAL_THR_GRID on ALL falls/blocks and plot x=FP-count, y=TPR.
# FP-count (NOT FPR): FPR=FP/(FP+TN) with the huge constant TN compresses the curve near 0. x-axis capped at
# FP<=_FPMAX (zoom into the operating region). A marker = the operating point: the MODE knob's anomaly_thr
# re-selected on ALL samples by maximizing the flow score.
#
# LEGEND shows each curve's pAUC15 = normalized partial AUC over FP<=_FPMAX (= mean best-achievable TPR while
# FP<=budget, averaged over the budget; in [0,1], higher = more falls caught at a low false-alarm cost). The
# per-curve FROZEN MODE CONFIG is PRINTED above each figure (kept OUT of the legend -- 7 full configs there
# would be unreadable), with the operating-point threshold + (FP,TPR).
# HONESTY: the curve is the SHIPPED config's IN-SAMPLE operating curve (knobs decided with OOF guidance, but
# the curve itself is on all data => mildly optimistic). The §30 OOF tables are the headline; this ROC is for
# shape / operating-point comparison. The 'none'-policy ROC reproduces the pre-parsimony §31 (regression check).
_eval_roc_methods = EVAL_METHODS + [EVAL_BASELINE]
_eval_cmap = plt.get_cmap('tab10')
_FPMAX = 15                                                         # FP-count x-axis cap + pAUC integration window


def _pauc(fpc, tpr, fpmax=_FPMAX, n=151):
    """Normalized partial AUC of the TPR-vs-FP-count curve over FP in [0, fpmax]: the mean best-achievable TPR
    at FP<=budget, averaged over the budget in [0,fpmax]. In [0,1]; higher = more falls caught at a low
    false-alarm cost. Uses the cumulative-max (upper-left ROC envelope) so threshold-sweep noise can't lower it."""
    o   = np.argsort(fpc, kind='stable')
    xf  = np.asarray(fpc, float)[o]
    env = np.maximum.accumulate(np.asarray(tpr, float)[o])         # best TPR achievable at FP <= each point
    grid = np.linspace(0.0, fpmax, n)
    idx  = np.searchsorted(xf, grid, side='right') - 1             # last curve point with FP <= grid budget
    vals = np.where(idx >= 0, env[np.clip(idx, 0, len(env) - 1)], 0.0)
    return float((np.diff(grid) * (vals[:-1] + vals[1:]) / 2.0).sum() / fpmax)   # trapezoid (np.trapz-free; NumPy 2 safe)


def _fmt_knob(knob):
    """Compact one-line knob config (the operating-point anomaly_thr is reported separately)."""
    ks = [k for k in ('centroidZ_thr', 'scale', 'power', 'scale_accel', 'scale_clf') if k in knob]
    return '  '.join(f"{k}={knob[k]:g}" for k in ks) or '(no weight knobs)'


for _policy in EVAL_PARSIMONY:
    for _flow, _flow_lbl in (('acc', 'Accuracy'), ('f1', 'F1')):
        plt.figure(figsize=(9, 6))
        _cfg_lines = []
        for _ci, _m in enumerate(_eval_roc_methods):
            _winners = eval_select_test(_m, _flow, _policy)['winners']
            _mode_knob, _ = aggregate_mode(_winners)               # MODE shipped knob-config (power-canonicalized)
            _fF, _fB = knob_flag_thr(lofo_scores(_mode_knob, calc_eval))   # over ALL falls/blocks
            _cells = cells_over_grid(_fF, _fB, list(allF), normal_gids)
            _tpr = _cells['TP'] / nF
            _fpc = _cells['FP']
            _color = _eval_cmap(_ci % 10)
            _au = _pauc(_fpc, _tpr)
            plt.plot(_fpc, _tpr, '-', color=_color, linewidth=1.8,
                     label=f"{canonical_method(_m)}  (pAUC15={_au:.3f})")
            _sc = flow_score_grid(_flow, _cells)                   # operating point: max flow score on all data
            # SHARED CONVENTION: ties -> LEFT EDGE of the top plateau (smallest thr attaining the best score),
            # matching _eval_fold_summaries / eval_select_test so this MARKER sits at the operating point the
            # protocol actually ships (negated secondary key => [-1] is max score then SMALLEST tied T).
            _bi = int(np.lexsort((-EVAL_THR_GRID, _sc))[-1])       # max score, then SMALLEST T (left edge)
            plt.scatter([_fpc[_bi]], [_tpr[_bi]], color=_color, s=70, zorder=5,
                        edgecolors='k', linewidths=0.6)
            _cfg_lines.append(f"    {canonical_method(_m):<40s} {_fmt_knob(_mode_knob):<52s} "
                              f"| op_thr={EVAL_THR_GRID[_bi]:>4.1f}  op=({int(_fpc[_bi])}FP,{_tpr[_bi]:.2f}TPR)  pAUC15={_au:.3f}")
        plt.xlim(0, _FPMAX)                                        # zoom into the operating region (FP-count <= _FPMAX)
        plt.ylim(0.0, 1.05)
        plt.xlabel('FP count (per-block false alarms)')
        plt.ylabel('TPR')
        plt.title(f'§31 ROC — Flow {_flow_lbl}, parsimony={_policy} '
                  f'(MODE shipped config/method; marker = max-{_flow_lbl} operating point; legend pAUC over FP<={_FPMAX})')
        plt.legend(loc='lower right', fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
        # per-curve frozen MODE configs PRINTED here (kept out of the legend -- 7 full configs there is unreadable)
        print(f"[§31] Flow {_flow_lbl} | policy={_policy} -- frozen MODE knob-config per curve "
              f"(op = max-{_flow_lbl} operating point on all data; pAUC15 = norm. area under TPR-vs-FP over FP<={_FPMAX}):")
        for _l in _cfg_lines:
            print(_l)
        print()

print(f"§31 ROC overlay (4 policies x 2 flows = 8 figures): each curve = that (flow,policy)'s MODE shipped config")
print(f"  swept over anomaly_thr on ALL data (in-sample, mildly optimistic), x-axis FP-count<={_FPMAX}. LEGEND =")
print(f"  pAUC15 (normalized area under TPR-vs-FP over FP<={_FPMAX}; mean best-achievable TPR in that band, [0,1]).")
print(f"  Per-curve frozen CONFIGS are PRINTED above each figure (out of the legend). §30 OOF tables are the")
print(f"  headline; policy='none' ~= the prior §31.")

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------

# Cell 51
# ===== SECTION (§32): fixed-threshold Accuracy comparison table (four parsimony policies) — prereqs: §29, §30 =====
# A variant of §30 with a SINGLE flow (Accuracy) and BOTH thresholds PINNED instead of swept:
#   * anomaly_thr  = 0.2 for EVERY method (no EVAL_THR_GRID sweep -- scored at the single T=0.2).
#   * centroidZ_thr = 0.5 for methods that INCLUDE velocity_weight, 0.4 for those that DON'T.
# Only the WEIGHT knobs (velocity scale/power, scale_accel, scale_clf) are still selected per fold by TRAIN
# Accuracy via the shared StratifiedGroupKFold(10) OOF (decide on 9 train folds, apply to held-out, pool).
# Adds clf_weight+accel_weight to the §30 set. REUSES §29's cached per-knob (fF,fB) filtered to the pinned
# centroidZ_thr (so the 6 EVAL_METHODS cost nothing extra; only clf_weight+accel_weight runs a fresh detector
# grid) and §29's eval_confusion at T=0.2. Prints ONE table per parsimony policy with ONLY the Accuracy column
# + A TP/FP/FN/TN, plus the Accuracy-axis monotonicity check. Winners cached in EVAL_FIXED_CACHE for the §33 ROC.

EVAL_FIXED_METHODS = EVAL_METHODS + ['clf_weight+accel_weight']   # §30 set + the new combo (drop added below)
_FIXED_ALL_METHODS = EVAL_FIXED_METHODS + [EVAL_BASELINE]
_FIXED_METHOD_ID   = {canonical_method(m): i for i, m in enumerate(_FIXED_ALL_METHODS)}   # stable tol_1se RNG id
_FIXED_OP_IDX      = int(np.argmin(np.abs(EVAL_THR_GRID - 0.2)))  # grid index of the 0.2 operating threshold
EVAL_FIXED_THR     = float(EVAL_THR_GRID[_FIXED_OP_IDX])          # pin anomaly_thr to the GRID value (==0.2) so §33 matches
_FIXED_THR1        = np.array([EVAL_FIXED_THR])                   # 1-element grid for vectorized train scoring
EVAL_FIXED_CACHE   = {}    # (canonical_method, policy) -> select/test result (consumed by §33)
_FIXED_ACC_CACHE   = {}    # canonical_method -> (per_knob_filtered, acc[fold][knob])  (policy-INDEPENDENT)


def _fixed_cz(method):
    """Pinned centroidZ_thr: 0.5 if velocity_weight is active, else 0.4."""
    return 0.5 if 'velocity_weight' in parse_method(method) else 0.4


def _fixed_per_knob_acc(method):
    """Filter §29's cached per-knob (fF,fB) to the pinned centroidZ_thr, then precompute per-fold per-knob TRAIN
    Accuracy at the fixed threshold. Policy-INDEPENDENT -> cached so the four policies share it. Reuses
    _eval_per_knob (the only costly detector pass; already cached for the 6 EVAL_METHODS by §30)."""
    cmeth = canonical_method(method)
    if cmeth in _FIXED_ACC_CACHE:
        return _FIXED_ACC_CACHE[cmeth]
    cz = _fixed_cz(method)
    per_knob = [t for t in _eval_per_knob(method) if abs(t[0]['centroidZ_thr'] - cz) < 1e-9]   # pin centroidZ_thr
    assert per_knob, f"no knob with centroidZ_thr={cz} for {cmeth}"
    acc = [[float(flow_score_grid('acc', cells_over_grid(fF, fB, EVAL_FOLDS[f][0], EVAL_FOLDS[f][1], _FIXED_THR1))[0])
            for (_c, _a, fF, fB) in per_knob] for f in range(CLF_K)]
    _FIXED_ACC_CACHE[cmeth] = (per_knob, acc)
    return per_knob, acc


def eval_select_test_fixed(method, policy='none'):
    """§30-style OOF select/test for ONE method with centroidZ_thr pinned (0.4/0.5 by velocity_weight) and
    anomaly_thr pinned to EVAL_FIXED_THR. Only the weight knobs are selected, by TRAIN Accuracy at the fixed
    threshold, per fold; the winner is applied to the held-out fold at the SAME fixed threshold; the 10 held-out
    folds pool into one OOF confusion matrix. Selection key = (Accuracy, parsimony) -- the threshold is constant
    so §30's plateau tie-break (LEFT EDGE of the top plateau) is INERT here: there is no plateau to resolve
    when anomaly_thr is pinned. Cached by (canonical_method, policy)."""
    cmeth = canonical_method(method)
    key = (cmeth, policy)
    if key in EVAL_FIXED_CACHE:
        return EVAL_FIXED_CACHE[key]
    per_knob, acc = _fixed_per_knob_acc(method)
    nk = len(per_knob)
    pflavor = 'n_active' if policy == 'tol_1se' else policy
    ptups = None if policy == 'none' else [_parsimony_tuple(pflavor, per_knob[k][1]) for k in range(nk)]
    TP = FP = FN = TN = 0
    winners = []
    for f in range(CLF_K):
        trF, trB, teF, teB = EVAL_FOLDS[f]
        row = acc[f]
        if policy == 'none':
            widx = max(range(nk), key=lambda k: row[k])                       # max acc; ties -> first (grid order)
        elif policy in ('n_active', 'total_scale'):
            widx = max(range(nk), key=lambda k: (row[k], tuple(-x for x in ptups[k])))   # acc, then simplest
        else:                                                                 # tol_1se: simplest within 1 boot SE
            best  = max(row)
            b_idx = max(range(nk), key=lambda k: row[k])
            rng   = np.random.default_rng([EVAL_SEED, _FIXED_METHOD_ID[cmeth], f])
            se    = _boot_se(per_knob[b_idx][2], per_knob[b_idx][3], trF, trB, EVAL_FIXED_THR, 'acc', rng)
            elig  = [k for k in range(nk) if row[k] >= best - se]
            widx  = min(elig, key=lambda k: ptups[k])                         # simplest eligible
        cfg, _axes, fF, fB = per_knob[widx]
        tp, fp, fn, tn = eval_confusion(fF, fB, teF, teB, EVAL_FIXED_THR)      # apply to held-out at fixed thr
        TP += tp; FP += fp; FN += fn; TN += tn
        winners.append(dict(_canon_inert(cfg), anomaly_thr=EVAL_FIXED_THR))
    res = dict(method=cmeth, flow='acc', policy=policy, TP=TP, FP=FP, FN=FN, TN=TN, winners=winners)
    EVAL_FIXED_CACHE[key] = res
    return res


# nested pairs for the Accuracy-axis monotonicity check (both contain velocity_weight; the non-velocity
# standalones -- accel_weight / clf_weight / clf_weight+accel_weight / drop -- ride raw-drop candidates, are
# NOT nested under velocity, and are excluded).
_fixed_toks   = {m: parse_method(m) for m in _FIXED_ALL_METHODS}
_fixed_nested = [(a, b) for a in _FIXED_ALL_METHODS for b in _FIXED_ALL_METHODS
                 if a != b and 'velocity_weight' in _fixed_toks[a] and _fixed_toks[a] < _fixed_toks[b]]

for _policy in EVAL_PARSIMONY:
    print("=" * 96)
    print(f"§32  fixed-threshold ACCURACY comparison  |  policy='{_policy}'  |  StratifiedGroupKFold({CLF_K}) OOF, "
          f"anomaly_thr={EVAL_FIXED_THR:g}, centroidZ_thr=0.5(vel)/0.4(non-vel)")
    print(f"  causal-TP [F-{EVAL_LB},F-{EVAL_GAP}], block-FP (L={CLF_BLOCK_L}); only weight knobs selected (by train Accuracy).")
    print("=" * 96)
    print(f"  {'method':<40s} {'A:Acc':>7s}   {'A TP/FP/FN/TN':>18s}")
    print("-" * 96)
    _accs = {}
    for _m in _FIXED_ALL_METHODS:
        r = eval_select_test_fixed(_m, _policy)
        a = flow_score('acc', r['TP'], r['FP'], r['FN'], r['TN'])
        _accs[canonical_method(_m)] = a
        _cells = f"{r['TP']}/{r['FP']}/{r['FN']}/{r['TN']}"
        print(f"  {r['method']:<40s} {a:>7.4f}   {_cells:>18s}")
    print("-" * 96)
    _viol = []
    for _sub, _sup in _fixed_nested:
        dA = _accs[canonical_method(_sup)] - _accs[canonical_method(_sub)]
        if dA < -1e-9:
            _viol.append(f"    {canonical_method(_sup)}  <  {canonical_method(_sub)}:  dAcc={dA:+.4f}")
    if _viol:
        print(f"  MONOTONICITY VIOLATIONS (super < nested sub, Accuracy; policy='{_policy}'):")
        for _v in _viol: print(_v)
    else:
        print(f"  monotonicity OK: every nested super-method >= its sub-methods on Accuracy (policy='{_policy}').")
    print()

print("How to read: A:Acc = OOF pooled Accuracy at the PINNED operating point (anomaly_thr=0.2; centroidZ_thr =")
print("  0.5 for velocity_weight methods, 0.4 otherwise); only the weight knobs are OOF-selected (by train")
print("  Accuracy). Accuracy ~ const+(TP-FP)/N (huge constant TN) so it is compressed near 100% -- read the")
print("  TP/FP/FN/TN cells alongside it. clf_weight+accel_weight is NEW vs §30. Winners are cached in")
print("  EVAL_FIXED_CACHE and consumed by the §33 ROC. (Contrast §30, which SWEEPS both thresholds.)")

# --- drop-method anomaly_thr sensitivity probe (centroidZ_thr=0.4 pinned; sweep a few LOW thresholds) ---
# 'drop' has no weight knobs, so its §32 config is unique (just centroidZ_thr=0.4) and the OOF pooled matrix
# equals the all-data matrix; here that single config is re-scored at several anomaly_thr values BELOW the
# pinned 0.2 to see how Accuracy / TP/FP/FN/TN move as the anomaly gate loosens (lower thr -> more TP & FP).
_drop_pk, _ = _fixed_per_knob_acc('drop')
assert len(_drop_pk) == 1, f"'drop' should have a single centroidZ_thr=0.4 config, got {len(_drop_pk)}"
_d_fF, _d_fB = _drop_pk[0][2], _drop_pk[0][3]
print()
print("=" * 96)
print(f"§32  'drop' anomaly_thr sensitivity  |  centroidZ_thr=0.4 (pinned)  |  over ALL {nF} falls / {nB} blocks")
print("=" * 96)
print(f"  {'anomaly_thr':>11s} {'A:Acc':>7s}   {'TP/FP/FN/TN':>18s}")
print("-" * 96)
for _T in (0.05, 0.1, 0.2, 0.3, EVAL_FIXED_THR):
    _tp, _fp, _fn, _tn = eval_confusion(_d_fF, _d_fB, list(allF), normal_gids, _T)
    _a = flow_score('acc', _tp, _fp, _fn, _tn)
    _cells = f"{_tp}/{_fp}/{_fn}/{_tn}"
    _tag = '  <- §32 pin' if abs(_T - EVAL_FIXED_THR) < 1e-9 else ''
    print(f"  {_T:>11.2f} {_a:>7.4f}   {_cells:>18s}{_tag}")
print("-" * 96)
print("  Lower anomaly_thr loosens the anomaly gate -> more candidates fire -> TP and FP both rise; Accuracy")
print("  tracks (const TN + (TP - FP))/N. (This probes the 'drop' baseline only; the table above is at 0.2.)")

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------

# Cell 52



# ----------------------------------------------------------------------------

# Cell 53
# ===== SECTION (§34): fixed-threshold ROC — velocity_weight+clf_weight vs drop (policy='none' only) — prereqs: §31, §32, §33 =====
# A FOCUSED §33: ONE figure, ONLY policy='none', ONLY the two headline methods (velocity_weight+clf_weight and
# the bare drop baseline). Identical machinery/look to §33 -- each method frozen to its §32 policy='none' MODE
# shipped config (aggregate_mode over the per-fold winners; pinned centroidZ_thr 0.5/0.4 + OOF-selected weight
# knobs), anomaly_thr swept over EVAL_THR_GRID on ALL falls/blocks (x=FP-count, y=TPR, x capped at FP<=_FPMAX),
# marker = the PINNED anomaly_thr=EVAL_FIXED_THR. Reuses §31's _pauc/_fmt_knob/_FPMAX/_eval_cmap and §29's
# knob_flag_thr/cells_over_grid; the frozen config is PRINTED under the figure. Isolates the milestone-5 headline
# method (velocity_weight+clf_weight) against the raw baseline.
_roc34_methods = ['velocity_weight+clf_weight', 'drop']
_roc34_policy  = 'none'

plt.figure(figsize=(9, 6))
_cfg_lines = []
for _ci, _m in enumerate(_roc34_methods):
    _winners = eval_select_test_fixed(_m, _roc34_policy)['winners']
    _mode_knob, _ = aggregate_mode(_winners)                  # §32 policy='none' MODE shipped config
    _fF, _fB = knob_flag_thr(lofo_scores(_mode_knob, calc_eval))     # over ALL falls/blocks
    _cells = cells_over_grid(_fF, _fB, list(allF), normal_gids)
    _tpr = _cells['TP'] / nF
    _fpc = _cells['FP']
    _color = _eval_cmap(_ci % 10)
    _au = _pauc(_fpc, _tpr)
    plt.plot(_fpc, _tpr, '-', color=_color, linewidth=1.8,
             label=f"{canonical_method(_m)}  (pAUC15={_au:.3f})")
    plt.scatter([_fpc[_FIXED_OP_IDX]], [_tpr[_FIXED_OP_IDX]], color=_color, s=70, zorder=5,
                edgecolors='k', linewidths=0.6)               # operating point = PINNED anomaly_thr (not maximized)
    _cfg_lines.append(f"    {canonical_method(_m):<40s} {_fmt_knob(_mode_knob):<52s} "
                      f"| op_thr={EVAL_THR_GRID[_FIXED_OP_IDX]:>4.1f}  "
                      f"op=({int(_fpc[_FIXED_OP_IDX])}FP,{_tpr[_FIXED_OP_IDX]:.2f}TPR)  pAUC15={_au:.3f}")
plt.xlim(0, _FPMAX)                                           # zoom into the operating region (FP-count <= _FPMAX)
plt.ylim(0.0, 1.05)
plt.xlabel('FP count (per-block false alarms)')
plt.ylabel('TPR')
plt.title(f"§34 fixed-thr ROC — velocity_weight+clf_weight vs drop, policy='{_roc34_policy}' "
          f"(MODE shipped config; marker = PINNED anomaly_thr={EVAL_FIXED_THR:g}; legend pAUC over FP<={_FPMAX})")
plt.legend(loc='lower right', fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print(f"[§34] Accuracy flow | policy='{_roc34_policy}' -- frozen MODE config per curve "
      f"(op = PINNED anomaly_thr={EVAL_FIXED_THR:g}; centroidZ_thr pinned 0.5/0.4; pAUC15 over FP<={_FPMAX}):")
for _l in _cfg_lines:
    print(_l)
print()
print(f"§34 focused fixed-thr ROC (policy='none'): velocity_weight+clf_weight vs the bare drop baseline, swept")
print(f"  over anomaly_thr on ALL data (in-sample, mildly optimistic); marker = pinned anomaly_thr={EVAL_FIXED_THR:g}.")
print(f"  Same machinery as §33; isolates the milestone-5 headline method against the baseline. §30/§32 OOF")
print(f"  tables remain the headline.")

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------

# Cell 54
# ===== SECTION: milestone-5 demo (clf_weight earns earlier prediction) — prereqs: §32 (Cell 40, eval_select_test_fixed), LOFO (aggregate_mode), clf classifier (Cell 33) =====
# --- Milestone 5 Demo (compare): THREE stacked panels; every method at its §33 policy='none' SHIPPED config, anomaly_thr=0.2 ---
#   Effective anomaly thr = anomaly_thr / (vel_w*clf_w) at a DECISION FRAME end_win; predicted-Z star at (end_win+gap, est_Z).
#   first-detect line = earliest detection in [F-M5_PRE, F+M5_PRE] (may be AT/AFTER the fall). "predict >=0.2s" := det <= F-2.
#   TOP (drop vs velocity_weight): eff thr @ F-gap; V-lines drop/velocity_weight first-det, gt_fall.
#   MID (velocity_weight vs velocity_weight+clf_weight): eff thr + predicted-Z @ the velocity_weight+clf_weight FIRST-DETECT
#       end-pattern (c_first); V-lines velocity_weight/velocity_weight+clf_weight first-det, gt_fall; clf 3rd axis.
#   NEW (velocity_weight vs velocity_weight+clf_weight): eff thr + predicted-Z @ F-gap; the velocity_weight+clf_weight
#       first-det V-line is REPLACED by a gt_fall-gap (F-2) V-line; clf 3rd axis.
#   x-axis truncated to +/-M5_PLOT_MARGIN frames around each fall. Exposes M5_VEL_CFG/M5_VELCLF_CFG/M5_GAP/M5_FALL_F.
M5_METHODS     = ['drop', 'velocity_weight', 'velocity_weight+clf_weight']
M5_POLICY      = 'none'
M5_ANOM_THR    = 0.2
M5_GAP         = EVAL_GAP
M5_PRE         = 30          # detection-search window (selection + first-detect)
M5_PLOT_MARGIN = 20          # x-axis half-width (frames before/after the fall)
M5_TOP_F = None; M5_BOT_F = None; M5_FALL_F = None     # set an int frame to override any panel's fall
_m5_cz   = {'drop': 0.4, 'velocity_weight': 0.5, 'velocity_weight+clf_weight': 0.5}

def _m5_first_in(dets, F, lo, hi):
    win = sorted(d for d in dets if F + lo <= d <= F + hi)
    return win[0] if win else None

def _m5_eff_thr(cfg, end_win):
    """Effective anomaly threshold = anomaly_thr / (vel_w*clf_w) at decision frame end_win. Returns (eff, vel_w, clf_w)."""
    end_win = int(end_win); start_win = end_win - 9
    if start_win < 0 or end_win >= len(centroidZ_history):
        return M5_ANOM_THR, 1.0, 1.0
    est_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * (M5_GAP * 0.1)
    Z_ref = centroidZ_history[start_win]
    ratio = max(0.0, (Z_ref - est_Z) / Z_ref) if Z_ref > 0 else 0.0
    vel_w = 1 + cfg.get('scale', 0.0) * (ratio ** cfg.get('power', 1.0))
    clf_w = 1 + cfg.get('scale_clf', 0.0) * clf_score_history[start_win]
    return M5_ANOM_THR / (vel_w * clf_w), vel_w, clf_w

def _m5_predZ(end_win):
    """(predicted frame, extrapolated Z) for a decision at end_win: frame end_win+gap, Z=Z[end_win]+Vz[end_win]*gap*0.1."""
    end_win = int(end_win)
    return end_win + M5_GAP, centroidZ_history[end_win] + centroidVz_history[end_win] * (M5_GAP * 0.1)

# §33 shipped MODE config per method (policy='none')
_m5_cfgs = {}
for _m in M5_METHODS:
    _knob, _ = aggregate_mode(eval_select_test_fixed(_m, M5_POLICY)['winners'])
    assert abs(_knob['centroidZ_thr'] - _m5_cz[_m]) < 1e-9, f"{_m}: shipped centroidZ_thr {_knob['centroidZ_thr']} != {_m5_cz[_m]}"
    _m5_cfgs[_m] = _knob
M5_VEL_CFG    = _m5_cfgs['velocity_weight']
M5_VELCLF_CFG = dict(_m5_cfgs['velocity_weight+clf_weight'], anomaly_thr=M5_ANOM_THR)   # consumed by the deep-look cell

_m5_dets    = {_m: calc_eval.detect_falls(HVRAE_loss_history, centroidZ_history, M5_ANOM_THR, **_lofo_kwargs(_m5_cfgs[_m]))[0]
               for _m in M5_METHODS}
_pred02     = lambda _m, F: _m5_first_in(_m5_dets[_m], F, -M5_PRE, -2) is not None
_first_near = lambda _m, F: _m5_first_in(_m5_dets[_m], F, -M5_PRE, M5_PRE)
_prelead    = lambda _m, F: (F - _m5_first_in(_m5_dets[_m], F, -M5_PRE, -1)) if _m5_first_in(_m5_dets[_m], F, -M5_PRE, -1) is not None else -1
def _m5_off(frame, F):
    d = F - frame
    return f"F-{d} ({d*0.1:.1f}s before)" if d > 0 else ("F (at fall)" if d == 0 else f"F+{-d} ({-d*0.1:.1f}s after)")

_allF  = [int(x) for x in gt_start_falls]
_top_c = [F for F in _allF if _pred02('velocity_weight', F) and not _pred02('drop', F)]
_bot_c = [F for F in _allF if _pred02('velocity_weight+clf_weight', F) and not _pred02('velocity_weight', F)]
print(f"[M5] shipped policy='{M5_POLICY}' + anomaly_thr={M5_ANOM_THR}, centroidZ_thr=0.4(drop)/0.5(vel,vel+clf):")
for _m in M5_METHODS:
    print(f"     {_m:32s} {_m5_cfgs[_m]}  -> predicts >=0.2s on {sum(_pred02(_m, F) for F in _allF)}/{len(_allF)} falls")
print(f"[M5] TOP candidates (velocity_weight>=0.2s & drop fails):       {_top_c}")
print(f"[M5] BOTTOM candidates (velocity_weight fails & vel+clf>=0.2s): {_bot_c}")
if not _top_c or not _bot_c:
    _ls = lambda _m, F: (f"{_prelead(_m,F)*0.1:.1f}s" if _prelead(_m,F) >= 0 else "miss")
    print("[M5] per-fall earliest-pre-fall lead  drop | velocity_weight | velocity_weight+clf_weight:")
    for F in _allF:
        print(f"     F={F}: {_ls('drop',F):>5s} | {_ls('velocity_weight',F):>5s} | {_ls('velocity_weight+clf_weight',F):>5s}")

_top_sorted = sorted(_top_c, key=lambda F: (0 if _first_near('drop', F) is None else 1, -_prelead('velocity_weight', F), F))
_bot_sorted = sorted(_bot_c, key=lambda F: (0 if _prelead('velocity_weight', F) >= 0 else 1, -_prelead('velocity_weight+clf_weight', F), F))
if M5_TOP_F  is None: M5_TOP_F  = _top_sorted[0] if _top_sorted else None
if M5_BOT_F  is None: M5_BOT_F  = _bot_sorted[0] if _bot_sorted else None
if M5_FALL_F is None: M5_FALL_F = next((F for F in _bot_sorted if F != M5_BOT_F), M5_BOT_F)
assert M5_TOP_F is not None, "no TOP fall (velocity_weight>=0.2s & drop fails) at anomaly_thr=0.2 -- set M5_TOP_F from the table."
assert M5_BOT_F is not None, "no BOTTOM fall (velocity_weight fails & velocity_weight+clf_weight>=0.2s) -- set M5_BOT_F from the table."
if M5_FALL_F == M5_BOT_F:
    print("[M5] NOTE: only one BOTTOM-criterion fall -> the deep-look cell reuses the bottom-panel fall.")
print(f"\n[M5] TOP fall F={M5_TOP_F}  |  MID/NEW fall F={M5_BOT_F}  |  deep-look fall F={M5_FALL_F}")

# decision frames: MID @ velocity_weight+clf_weight first-detect (c_first); NEW @ F-gap
_c_first = _first_near('velocity_weight+clf_weight', M5_BOT_F)      # <= F-2 (vel+clf predicts >=0.2s on a bottom candidate)
_new_end = M5_BOT_F - M5_GAP                                        # F-gap decision frame
_eff_vel_top                 = _m5_eff_thr(M5_VEL_CFG,    M5_TOP_F - M5_GAP)[0]
_eff_vel_mid, _eff_velclf_mid = _m5_eff_thr(M5_VEL_CFG, _c_first)[0], _m5_eff_thr(M5_VELCLF_CFG, _c_first)[0]
_eff_vel_new, _eff_velclf_new = _m5_eff_thr(M5_VEL_CFG, _new_end)[0], _m5_eff_thr(M5_VELCLF_CFG, _new_end)[0]
_mid_predframe, _mid_predZ = _m5_predZ(_c_first)
_new_predframe, _new_predZ = _m5_predZ(_new_end)
def _m5_vline(_m, F, color):
    fr = _first_near(_m, F)
    return [(fr, color, f"{_m} first={_m5_off(fr, F)}")] if fr is not None else []

# three SEPARATE figures (one per panel); legend placed BELOW each axes (outside the data); x-axis +/- M5_PLOT_MARGIN
_m5_panels = [
    dict(F=M5_TOP_F, fname='milestone5_top.png', accel=None,
         title="caught by velocity_weight, missed by base-algorithm",
         subtitle="",
         thr=[(M5_ANOM_THR, "gray", f"anomaly_thr={M5_ANOM_THR}"),
              (_eff_vel_top, "orange", f"eff_thr velocity_weight={_eff_vel_top:.3f}")],
         vlines=_m5_vline('drop', M5_TOP_F, "blue") + _m5_vline('velocity_weight', M5_TOP_F, "magenta"),
         pp=None),
    dict(F=M5_BOT_F, fname='milestone5_mid.png', accel={"clf_score": (clf_score_history, "b")},
         title="caught by velocity_weight+clf_weight, missed by velocity_weight and base-algorithm",
         subtitle="",
         thr=[(M5_ANOM_THR, "gray", f"anomaly_thr={M5_ANOM_THR}"),
              (_eff_vel_mid, "orange", f"eff_thr velocity_weight={_eff_vel_mid:.3f}"),
              (_eff_velclf_mid, "green", f"eff_thr velocity_weight+clf_weight={_eff_velclf_mid:.3f}")],
         vlines=_m5_vline('velocity_weight', M5_BOT_F, "magenta") + _m5_vline('velocity_weight+clf_weight', M5_BOT_F, "green"),
         pp=(_mid_predframe, _mid_predZ, f"predicted Z={_mid_predZ:.2f}m")),
    dict(F=M5_BOT_F, fname='milestone5_new.png', accel={"clf_score": (clf_score_history, "b")},
         title="caught by velocity_weight+clf_weight, missed by velocity_weight and base-algorithm",
         subtitle="",
         thr=[(M5_ANOM_THR, "gray", f"anomaly_thr={M5_ANOM_THR}"),
              (_eff_vel_new, "orange", f"eff_thr velocity_weight={_eff_vel_new:.3f}"),
              (_eff_velclf_new, "green", f"eff_thr velocity_weight+clf_weight={_eff_velclf_new:.3f}")],
         vlines=_m5_vline('velocity_weight', M5_BOT_F, "magenta") + [(_new_end, "black", f"gt_fall-gap (F-{M5_GAP})")],
         pp=(_new_predframe, _new_predZ, f"predicted Z={_new_predZ:.2f}m")),
]
for _p in _m5_panels:
    _fig, _ax = plt.subplots(figsize=(13, 6))
    _fig.subplots_adjust(right=0.85, bottom=0.32)        # reserve room for the clf-axis label + the below-legend BEFORE plot_fall_window's twinx
    plot_fall_window(gt_frame=_p['F'], centroidZ_history=centroidZ_history,
                     loss_histories={"Anomaly Score": (HVRAE_loss_history, "r")}, gt_label="gt_start_fall",
                     plot_margin=M5_PLOT_MARGIN, threshold_line=_p['thr'], labeled_detections=_p['vlines'],
                     predicted_point=_p['pp'], accel_history=_p['accel'], accel_color="b",
                     third_axis_label=("clf onset prob." if _p['accel'] else None),
                     title=_p['title'], subtitle=_p['subtitle'], ax=_ax, show=False)
    _ax.set_xlim(_p['F'] - M5_PLOT_MARGIN, _p['F'] + M5_PLOT_MARGIN)
    _h, _l = [], []                                       # re-collect labels from ax1 + its twins, move the legend OUTSIDE (below)
    for _a in _fig.axes:
        _hh, _ll = _a.get_legend_handles_labels(); _h += _hh; _l += _ll
    if _ax.get_legend() is not None:
        _ax.get_legend().remove()
    _ax.legend(_h, _l, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize='small')
    _fig.savefig(os.path.join(project_path, 'data', 'DS2', _p['fname']), dpi=150, bbox_inches='tight')
    plt.show()

# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------

# Cell 55
# --- Milestone 5 Demo: velocity_weight+clf_weight deep look (adds a clf_score_history axis) ---
# Cell-26-style deep look of velocity_weight+clf_weight on a SECOND bottom-criterion fall (M5_FALL_F:
# velocity_weight+clf_weight predicts >=0.2s before, velocity_weight does not), at the §33 shipped config +
# anomaly_thr=0.2. Adds a THIRD y-axis + curve for clf_score_history, and THREE effective-threshold H-lines:
# anomaly_thr, eff(velocity_weight only, via M5_VEL_CFG), eff(velocity_weight+clf_weight) -- showing velocity then
# clf each lower the bar. (loss is window-aligned; centroidZ/clf_score are per-frame; weights at the F-gap window.)
_m5_cfg   = M5_VELCLF_CFG     # §33 shipped velocity_weight+clf_weight config + anomaly_thr=0.2 (from the compare cell)
demo_gap  = M5_GAP            # gap = 2 (from the compare cell)
frame_dur = 0.1; win_len = 10
_scale    = _m5_cfg.get('scale', 1.0); _power = _m5_cfg.get('power', 1.0); _sclf = _m5_cfg.get('scale_clf', 0.0)
_anom_thr = _m5_cfg['anomaly_thr']
_scaleA   = M5_VEL_CFG.get('scale', 0.0); _powerA = M5_VEL_CFG.get('power', 1.0)   # velocity_weight-only config

gt_hit    = int(M5_FALL_F)
end_win   = gt_hit - demo_gap
start_win = end_win - (win_len - 1)
estimated_Z = centroidZ_history[end_win] + centroidVz_history[end_win] * (demo_gap * frame_dur)
Z_ref     = centroidZ_history[start_win]
ratio     = max(0, (Z_ref - estimated_Z) / Z_ref) if Z_ref > 0 else 0
vel_w     = 1 + _scale  * (ratio ** _power)        # velocity weight (velocity_weight+clf_weight config)
vel_wA    = 1 + _scaleA * (ratio ** _powerA)       # velocity weight (velocity_weight-only config)
anom_idx  = end_win - (win_len - 1)
clf_w     = 1 + _sclf * clf_score_history[anom_idx]
effective_thr = _anom_thr / (vel_w * clf_w)        # eff thr, velocity_weight+clf_weight
eff_vel       = _anom_thr / vel_wA                 # eff thr, velocity_weight only
anomaly_score = HVRAE_loss_history[anom_idx] if 0 <= anom_idx < len(HVRAE_loss_history) else 0
pred_frame = end_win + demo_gap

plot_fall_window(
    gt_frame=gt_hit, centroidZ_history=centroidZ_history,
    loss_histories={"Anomaly Score": (HVRAE_loss_history, "r")},
    right_axis="anomaly", gt_label="gt_start_fall", plot_margin=15,
    labeled_detections=[(start_win, "green", f"win_start={start_win}"), (end_win, "cyan", f"win_end={end_win}")],
    predicted_point=(pred_frame, estimated_Z, f"predicted Z={estimated_Z:.2f}m"),
    threshold_line=[(_anom_thr, "gray", f"anomaly_thr={_anom_thr:g}"),
                    (eff_vel, "orange", f"eff_thr velocity_weight={eff_vel:.3f}"),
                    (effective_thr, "purple", f"eff_thr velocity_weight+clf_weight={effective_thr:.3f}")],
    accel_history={"clf_score": (clf_score_history, "b")}, accel_color="b", third_axis_label="clf onset prob.",
    title="Milestone 5: velocity_weight+clf_weight deep look",
    subtitle=(f"gap={demo_gap}, vel_w={vel_w:.2f}(s={_scale:g},p={_power:g}) clf_w={clf_w:.2f}(s_clf={_sclf:g}) | "
              f"anomaly_thr={_anom_thr:g} -> eff(velocity_weight)={eff_vel:.3f} -> eff(+clf)={effective_thr:.3f}"),
)

# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------

# Cell 56
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION (§26): OOF two-metric comparison toolkit — prereqs: SETUP + Comparison toolkit + clf classifier (§24) + the REFACTORED LOFO selector (run_lofo returns per_fall) =====
# # Honest replacement for the parked in-sample F1/F2 comparison cells. Ranks the composable token methods
# # with the two CO-PRIMARY metrics from evaluation_protocol.md, all at ONE operating point fixed in advance:
# #   Metric 1  Sensitivity @ <=B false-alarm clusters -- OOF leave-one-fall-out catch rate (run_lofo),
# #             single-method Wilson CI (_wilson), PAIRED-bootstrap dTPR CI for A/B (one resample of the
# #             falls applied to BOTH; CI excludes 0 => significant).  [evaluation_protocol.md §4]
# #   Metric 2  Earliness @ the matched operating point -- median lead, compared PAIRED on the intersection
# #             of falls BOTH methods catch, via Wilcoxon signed-rank + paired-bootstrap median-dlead CI. [§5]
# # Dominance only if A is >= B on BOTH axes within CIs; otherwise a trade-off is surfaced (§6). Every number
# # is out-of-fold -- the in-sample TP/FP/FN in cell 46 / the parked cells are diagnostics only.
# # Reuses run_lofo / _wilson / lead_time_for_fall / lofo_calibrate / canonical_method (LOFO selector cell).
# from scipy.stats import wilcoxon
#
# # --- design choices FIXED IN ADVANCE (evaluation_protocol.md §0/§2.1); set here, never per comparison ---
# COMP_GAP       = 2      # prediction_gap (frames) -- the shipped LOFO gap
# COMP_BUDGET    = 3      # false-alarm budget B: <=3 FP clusters over DS2 (the caregiver-nuisance ceiling)
# COMP_NBOOT     = 2000   # bootstrap replicates
# COMP_SEED      = 0      # RNG seed so every CI reproduces exactly
# COMP_MIN_PAIRS = 6      # min intersection size to trust a Wilcoxon p / count the lead axis in the verdict
# FRAME_DT       = 0.1    # s per frame (10 fps): lead frames -> seconds
#
# # Distinct methods to characterize (each run through LOFO ONCE, cached). accel_gate token intentionally excluded.
# COMPARE_METHODS = [
#     'drop',
#     'velocity_weight',
#     'velocity_weight+accel_extrapolation',
#     'velocity_weight+accel_weight',
#     'velocity_weight+clf_weight',
#     'velocity_weight+accel_weight+clf_weight',
#     'accel_weight',
#     'clf_weight',
# ]
# # Comparison pairs grouped by question. Each (A, B) asks "is A better than B?".
# COMPARE_PAIRS = [
#     ("Anchor + token marginals (vs velocity_weight)", [
#         ('velocity_weight', 'drop'),
#         ('velocity_weight+accel_weight', 'velocity_weight'),
#         ('velocity_weight+clf_weight', 'velocity_weight'),
#         ('velocity_weight+accel_extrapolation', 'velocity_weight'),
#     ]),
#     ("Standalone weights vs the raw-drop base", [
#         ('accel_weight', 'drop'),
#         ('clf_weight', 'drop'),
#     ]),
#     ("Stacking (the full triple)", [
#         ('velocity_weight+accel_weight+clf_weight', 'velocity_weight+accel_weight'),
#         ('velocity_weight+accel_weight+clf_weight', 'velocity_weight+clf_weight'),
#         ('velocity_weight+accel_weight+clf_weight', 'velocity_weight'),
#     ]),
#     ("Cross-channel", [
#         ('velocity_weight+accel_weight', 'velocity_weight+clf_weight'),
#         ('velocity_weight+accel_extrapolation', 'velocity_weight+accel_weight'),
#     ]),
# ]
# # Methods to skip on a slow session (drops the method AND any pair using it). The triple's grid is
# # ~1875 knob-combos x 50 folds (~25x bare velocity_weight). e.g. {'velocity_weight+accel_weight+clf_weight'}.
# COMPARE_SKIP = set()
#
# # ---------------------------------------------------------------------------------------------------------
# # LOFO_CACHE + lofo_cached live in the LOFO selector cell (shared with the shipping cell so the heavy
# # LOFO computes once). Do NOT re-init LOFO_CACHE here -- it would wipe the shipping cell's cached results.
#
# def _pct_ci(samples, lo=2.5, hi=97.5):
#     return (float(np.percentile(samples, lo)), float(np.percentile(samples, hi)))
#
# def paired_delta_tpr(rA, rB, n_boot=COMP_NBOOT, seed=COMP_SEED):
#     """Metric 1 (A/B): paired-bootstrap CI on dTPR = TPR_A - TPR_B over ALL falls (a miss is a real 0).
#     One resample of the falls applied to BOTH methods per replicate (evaluation_protocol.md §4)."""
#     assert (rA['gap'], rA['budget']) == (rB['gap'], rB['budget']), "compare at the SAME gap & budget"
#     assert set(rA['per_fall']) == set(rB['per_fall']), "dTPR needs both methods scored on the same fall set"
#     keys = sorted(rA['per_fall'])
#     cA = np.array([1.0 if rA['per_fall'][k]['caught'] else 0.0 for k in keys])
#     cB = np.array([1.0 if rB['per_fall'][k]['caught'] else 0.0 for k in keys])
#     n = len(keys)
#     rng = np.random.default_rng(seed)
#     boot = np.empty(n_boot)
#     for b in range(n_boot):
#         idx = rng.integers(0, n, n)                 # ONE resample -> both methods
#         boot[b] = cA[idx].mean() - cB[idx].mean()
#     return dict(dtpr=float(cA.mean() - cB.mean()), ci=_pct_ci(boot), n=n)
#
# def paired_lead(rA, rB, n_boot=COMP_NBOOT, seed=COMP_SEED, min_pairs=COMP_MIN_PAIRS):
#     """Metric 2 (A/B): on the intersection of falls BOTH catch (finite leads), d = lead_A - lead_B (frames;
#     +ve => A earlier). Wilcoxon signed-rank p + paired-bootstrap CI on the median d (evaluation_protocol.md §5)."""
#     pf_a, pf_b = rA['per_fall'], rB['per_fall']
#     keys = sorted(k for k in pf_a
#                   if pf_a[k]['caught'] and pf_b[k]['caught']
#                   and np.isfinite(pf_a[k]['lead']) and np.isfinite(pf_b[k]['lead']))
#     d = np.array([pf_a[k]['lead'] - pf_b[k]['lead'] for k in keys], dtype=float)
#     n = len(d)
#     if n == 0:
#         return dict(med=float('nan'), ci=(float('nan'), float('nan')), p=float('nan'), n=0)
#     med = float(np.median(d))
#     if n < min_pairs:                       # too few pairs for a meaningful p; the CI is the finding
#         p = float('nan')
#     elif np.allclose(d, 0.0):               # no difference -> Wilcoxon undefined
#         p = 1.0
#     else:
#         try:
#             p = float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)
#         except ValueError:
#             p = float('nan')
#     if n < 2:                               # single pair -> no interval
#         return dict(med=med, ci=(float('nan'), float('nan')), p=p, n=n)
#     rng = np.random.default_rng(seed)
#     boot = np.empty(n_boot)
#     for b in range(n_boot):
#         idx = rng.integers(0, n, n)
#         boot[b] = np.median(d[idx])
#     return dict(med=med, ci=_pct_ci(boot), p=p, n=n)
#
# def _axis(ci):
#     """CI sign vs 0: 'A' if strictly >0, 'B' if strictly <0, else 'tie' (contains 0 or nan)."""
#     lo, hi = ci
#     if lo != lo or hi != hi:
#         return 'tie'
#     if lo > 0: return 'A'
#     if hi < 0: return 'B'
#     return 'tie'
#
# def verdict(tpr_axis, lead_axis):
#     """3x3 dominance table (delta = A - B). A dominates iff it wins >=1 axis and is not the loser on the
#     other; opposite wins => trade-off; both tie => inconclusive (evaluation_protocol.md §6)."""
#     pair = (tpr_axis, lead_axis)
#     if pair in {('A', 'A'), ('A', 'tie'), ('tie', 'A')}: return "A dominates (>= on both axes within CIs)"
#     if pair in {('B', 'B'), ('B', 'tie'), ('tie', 'B')}: return "B dominates (>= on both axes within CIs)"
#     if pair in {('A', 'B'), ('B', 'A')}:                 return "TRADE-OFF (one more sensitive, the other earlier)"
#     return "inconclusive (CIs contain 0 on both axes)"
#
# def _ci(ci, fmt='.3f'):
#     return f"[{ci[0]:{fmt}}, {ci[1]:{fmt}}]"
#
# def method_headline(method, gap=COMP_GAP, budget=COMP_BUDGET, verbose=True):
#     """Single-method Metric-1 headline + median lead (OOF only)."""
#     r = lofo_cached(method, gap, budget, verbose=verbose)
#     leads = np.array(r['leads'], dtype=float)
#     mf = float(np.median(leads)) if len(leads) else float('nan')
#     return dict(method=r['method'], oof_tpr=r['oof_tpr'], ncaught=r['ncaught'], n=r['n'],
#                 wilson=r['wilson'], med_lead_f=mf, med_lead_s=mf * FRAME_DT, n_lead=len(leads))
#
# def compare_oof(mA, mB, gap=COMP_GAP, budget=COMP_BUDGET, n_boot=COMP_NBOOT, seed=COMP_SEED):
#     """Print the two-metric A/B block (evaluation_protocol.md §6/§7) and return the numbers.
#     A = first method, B = second; +dTPR => A more sensitive, +dlead => A fires earlier."""
#     rA = lofo_cached(mA, gap, budget)
#     rB = lofo_cached(mB, gap, budget)
#     dt = paired_delta_tpr(rA, rB, n_boot, seed)
#     dl = paired_lead(rA, rB, n_boot, seed)
#     print("=" * 104)
#     print(f"A = {rA['method']}")
#     print(f"B = {rB['method']}        (gap={gap}, budget <= {budget} FP clusters, OOF leave-one-fall-out)")
#     print("-" * 104)
#     for tag, r in (('A', rA), ('B', rB)):
#         lead = np.array(r['leads'], float); mf = float(np.median(lead)) if len(lead) else float('nan')
#         print(f"  [{tag}] OOF-TPR={r['oof_tpr']:.3f} ({r['ncaught']}/{r['n']})  Wilson95% {_ci(r['wilson'])}   "
#               f"median lead={mf:.1f} fr ({mf * FRAME_DT:.2f} s, n={len(lead)})")
#     print("-" * 104)
#     sig1 = 'SIGNIFICANT' if _axis(dt['ci']) != 'tie' else 'n.s. (CI contains 0)'
#     print(f"  Metric 1  dTPR (A-B) = {dt['dtpr']:+.3f}   paired-bootstrap 95% CI {_ci(dt['ci'])}   {sig1}   [n={dt['n']} falls]")
#     pstr = f"Wilcoxon p={dl['p']:.3f}" if dl['p'] == dl['p'] else "Wilcoxon p=n/a"
#     note = "" if dl['n'] >= COMP_MIN_PAIRS else f"  (n<{COMP_MIN_PAIRS}: not counted in verdict; CI is the finding)"
#     print(f"  Metric 2  median dlead (A-B) = {dl['med']:+.1f} fr ({dl['med'] * FRAME_DT:+.2f} s)   "
#           f"paired-bootstrap 95% CI {_ci(dl['ci'], '.1f')} fr   {pstr}   [intersection n={dl['n']}]{note}")
#     tpr_axis = _axis(dt['ci'])
#     lead_axis = _axis(dl['ci']) if dl['n'] >= COMP_MIN_PAIRS else 'tie'
#     print(f"  VERDICT: {verdict(tpr_axis, lead_axis)}")
#     print("=" * 104)
#     return dict(A=rA['method'], B=rB['method'], dtpr=dt, dlead=dl, tpr_axis=tpr_axis, lead_axis=lead_axis)
#
# _npairs = sum(len(p) for _, p in COMPARE_PAIRS)
# print("OOF two-metric comparison toolkit ready (lofo_cached, paired_delta_tpr, paired_lead, verdict, compare_oof).")
# print(f"  operating point: budget B <= {COMP_BUDGET} FP clusters, gap={COMP_GAP}, seed={COMP_SEED}, n_boot={COMP_NBOOT}")
# print(f"  {len(COMPARE_METHODS)} methods (skip={sorted(COMPARE_SKIP) or 'none'}), {_npairs} comparison pairs.")
# print("  NOTE: the triple velocity_weight+accel_weight+clf_weight is ~25x bare velocity_weight; full roster")
# print("        ~ several minutes on Colab. Add heavy methods to COMPARE_SKIP to trim.")


# ----------------------------------------------------------------------------

# Cell 57
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION (§27): OOF single-method headline table — prereqs: §26 toolkit =====
# # Runs each roster method through LOFO ONCE (fills LOFO_CACHE) and prints the evaluation_protocol.md §7
# # reporting template. THESE ARE THE HONEST OUT-OF-FOLD HEADLINE NUMBERS (the in-sample all-50 TP/FP/FN in
# # cell 46 / the parked cells are diagnostics only). First run is several minutes (the triple dominates cost).
# print("=" * 104)
# print(f"OOF single-method headline  |  budget B <= {COMP_BUDGET} FP clusters, gap={COMP_GAP}, seed={COMP_SEED}")
# print("  knobs selected leave-one-fall-out; anomaly threshold CALIBRATED to B per fold (not swept); "
#       "Wilson = analytic CI of the OOF catch rate.")
# print("=" * 104)
# print(f"  {'method':<42s} {'OOF-TPR':>8s} {'caught':>8s}  {'Wilson 95% CI':>18s}  {'med lead (s)':>14s}")
# print("-" * 104)
# for m in COMPARE_METHODS:
#     if m in COMPARE_SKIP:
#         print(f"  {m:<42s}   [skipped — in COMPARE_SKIP]")
#         continue
#     h = method_headline(m, verbose=True)
#     print(f"  {h['method']:<42s} {h['oof_tpr']:>8.3f} {h['ncaught']:>4d}/{h['n']:<3d}  "
#           f"{_ci(h['wilson']):>18s}  {h['med_lead_s']:>8.2f} (n={h['n_lead']})")
# print("-" * 104)
# print("Honesty conditions (evaluation_protocol.md §7): budget B fixed in advance; all knobs out-of-fold;")
# print("threshold calibrated, not swept; RNG seed fixed. At ~50 falls the CI is wide — the CI is the finding.")


# ----------------------------------------------------------------------------

# Cell 58
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION (§28): OOF pairwise comparison (two co-primary metrics) — prereqs: §26 toolkit (+ §27 fills the cache) =====
# # Each pair asks "is A better than B?" with Metric 1 (paired dTPR CI) and Metric 2 (paired median dlead CI +
# # Wilcoxon). Verdict = dominance only if >= on BOTH within CIs, else trade-off / inconclusive (§6). Cheap
# # after §27 (all methods cached); a cold run fills the cache here.
# for _title, _pairs in COMPARE_PAIRS:
#     print("\n" + "#" * 104)
#     print(f"###  {_title}")
#     print("#" * 104)
#     for _mA, _mB in _pairs:
#         if _mA in COMPARE_SKIP or _mB in COMPARE_SKIP:
#             print(f"\n[skipped: {_mA}  vs  {_mB}  (method in COMPARE_SKIP)]")
#             continue
#         compare_oof(_mA, _mB)


# ----------------------------------------------------------------------------

# Cell 59
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: drop <-> velocity (TP/FN) — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # Self-contained: selects (and caches) the methods it needs via ensure_selected; depends on no other section.
# config_results_dv = {}
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     drp = ensure_selected('drop', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     print_top3('drop', drp)
#     print_top3('velocity_weight', velo)
#     config_results_dv[gap] = compare_pair('drop', drp, None, 'velocity_weight', velo, None)
#     report_tpfn(config_results_dv[gap], 'drop', None, 'blue', 'velocity_weight', None, 'green')


# ----------------------------------------------------------------------------

# Cell 60
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: drop <-> velocity (FP) — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # Self-contained: re-derives the comparison via ensure_selected (does not depend on the TP/FN cell).
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     drp = ensure_selected('drop', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     res = compare_pair('drop', drp, None, 'velocity_weight', velo, None)
#     report_fp(res, 'drop', None, 'blue', 'velocity_weight', None, 'green')


# ----------------------------------------------------------------------------

# Cell 61
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: accel quadratic-Az vs numeric-Az — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # numeric_acceleration is declared HERE (local); the quadratic centroidAz_history comes from SETUP (cell 8).
# def numeric_acceleration(velocity_history, win=10):
#     """Causal Az (m/s^2) from a backward linear fit of a velocity series (finite-difference).
#     At index i, slope of a line fit to velocity_history[i-win+1:i+1] divided by dt=0.1.
#     Fewer than 2 samples -> 0.0. Aligned to velocity_history."""
#     dt = 0.1
#     v = np.asarray(velocity_history, dtype=float)
#     n = len(v)
#     az = [0.0] * n
#     for i in range(n):
#         lo = max(0, i - win + 1)
#         seg = v[lo:i + 1]
#         if len(seg) < 2:
#             continue
#         tau = np.arange(len(seg), dtype=float)
#         az[i] = np.polyfit(tau, seg, 1)[0] / dt  # (m/s)/frame -> m/s^2
#     return az

# centroidAz_numeric = numeric_acceleration(centroidVz_history, win=10)

# # Sanity: 3 falls, quadratic (setup) vs numeric Az on one axis (+ centroidZ for reference).
# demo_falls = [int(gt_start_falls[k]) for k in range(min(3, len(gt_start_falls)))]
# for gt_hit in demo_falls:
#     lo = max(0, gt_hit - 25); hi = min(len(centroidZ_history), gt_hit + 26)
#     fr = np.arange(lo, hi)
#     fig, axz = plt.subplots(figsize=(12, 4))
#     axz.set_xlabel("Frame"); axz.set_ylabel("Centroid Z (m)", color="k")
#     axz.plot(fr, np.asarray(centroidZ_history)[lo:hi], "k-", lw=2, label="centroidZ")
#     axz.axvline(gt_hit, color="orange", ls="--", lw=2, label=f"gt_start_fall={gt_hit}")
#     axa = axz.twinx(); axa.set_ylabel("Accel (m/s$^2$)", color="gray")
#     axa.plot(fr, np.asarray(centroidAz_history)[lo:hi], "g-", lw=1.5, label="quadratic Az (win=10)")
#     axa.plot(fr, np.asarray(centroidAz_numeric)[lo:hi], "m--", lw=1.5, label="numeric Az (radar Vz, win=10)")
#     axa.axhline(0.0, color="gray", ls=":", alpha=0.3)
#     l1, lb1 = axz.get_legend_handles_labels(); l2, lb2 = axa.get_legend_handles_labels()
#     axz.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize="small")
#     plt.title(f"Acceleration: quadratic vs numeric (GT fall {gt_hit})")
#     plt.tight_layout(); plt.show()

# # ---- Per gap: accel-quad (ensure_selected, cached) vs accel-numeric (own selection) ----
# config_results_qn = {}
# for gap in GAPS:
#     quad = ensure_selected('velocity_weight+accel_extrapolation+accel_gate', gap)   # sets calc/prediction_gap=gap; caches the quadratic-Az accel top
#     numeric = select_top_configs('velocity_weight+accel_extrapolation+accel_gate', HVRAE_loss_history, az_history=centroidAz_numeric)
#     print(f"\n################  GAP = {gap}  ################")
#     print_top3('accel (quadratic Az)', quad)
#     print_top3('accel (numeric Az)', numeric)
#     config_results_qn[gap] = compare_pair('accel-quad', quad, centroidAz_history,
#                                           'accel-numeric', numeric, centroidAz_numeric)
#     report_tpfn(config_results_qn[gap], 'accel-quad', centroidAz_history, 'green',
#                 'accel-numeric', centroidAz_numeric, 'darkorange')
#     report_fp(config_results_qn[gap], 'accel-quad', centroidAz_history, 'green',
#               'accel-numeric', centroidAz_numeric, 'darkorange')


# ----------------------------------------------------------------------------

# Cell 62
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: accel ROC sweep (drop / weighted-velocity / accel) — prereqs: SETUP (cells 1-10) =====
# # --- Cell 34 (B): accel ROC sweep (anomaly-threshold sweep, gap in [2,3,4], HVRAE) ---
# MVP = dict(weight_scale=3.5, weight_power=1.0)  # fixed weighted-velocity baseline
# # Gate levels reused by cells 33/35/36 selection grid is separate; these are just for the ROC display.
# ACCEL_THR_LEVELS = {'small': 2.0, 'medium': 4.0, 'large': 6.0}

# for gap in GAPS:
#     prediction_gap = gap
#     calc = compute_metric_early_predict(prediction_gap=gap, lower_bound=5)
#     print(f"\n################  GAP = {gap}  ################")

#     # (1) Sweep accel_thr to gauge gate levels: best TPR achievable at <=2 FP.
#     print(f"accel_thr sweep (gap={gap}, centroidZ_thr=0.6, anomaly threshold swept internally):")
#     for at in np.arange(0.0, 9.01, 0.5):
#         tpr, fpr = calc.cal_roc_anomaly(
#             HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
#             method='velocity_weight+accel_extrapolation+accel_gate', centroidVz_history=centroidVz_history,
#             centroidAz_history=centroidAz_history, accel_thr=(at if at > 0 else None),
#             centroidZ_thr=0.6, **MVP)
#         cand = [tpr[i] for i in range(len(fpr)) if fpr[i] <= 2]
#         print(f"  accel_thr={at:4.1f} (~{at/9.8:.2f} g): max TPR @<=2 FP = {max(cand) if cand else 0.0:.3f}")

#     # (2) ROC comparison: drop / weighted-velocity (MVP) / accel #1-only / accel #1+#2 (3 gate levels).
#     for cz_thr in [0.4, 0.6, 0.8]:
#         plt.figure(figsize=(10, 6))
#         tpr, fpr = calc.cal_roc_anomaly(
#             HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
#             method='drop', centroidZ_thr=cz_thr)
#         plt.plot(fpr, tpr, 'k-', linewidth=2, label='drop')

#         tpr, fpr = calc.cal_roc_anomaly(
#             HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
#             method='velocity_weight', centroidVz_history=centroidVz_history, centroidZ_thr=cz_thr, **MVP)
#         plt.plot(fpr, tpr, 'b--', linewidth=2, label='weighted-velocity (MVP)')

#         tpr, fpr = calc.cal_roc_anomaly(
#             HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
#             method='velocity_weight+accel_extrapolation+accel_gate', centroidVz_history=centroidVz_history,
#             centroidAz_history=centroidAz_history, accel_thr=None, centroidZ_thr=cz_thr, **MVP)
#         plt.plot(fpr, tpr, 'g-', linewidth=2, label='accel #1 (no gate)')

#         for (name, at), color in zip(ACCEL_THR_LEVELS.items(), ['c', 'm', 'r']):
#             tpr, fpr = calc.cal_roc_anomaly(
#                 HVRAE_loss_history, centroidZ_history, gt_start_falls, gt_predict_frames,
#                 method='velocity_weight+accel_extrapolation+accel_gate', centroidVz_history=centroidVz_history,
#                 centroidAz_history=centroidAz_history, accel_thr=at, centroidZ_thr=cz_thr, **MVP)
#             plt.plot(fpr, tpr, color=color, linewidth=2, label=f'accel #1+#2 (thr {name}={at})')

#         plt.xlim(-0.1, 31)
#         plt.xticks(np.arange(0, 32, 2))
#         plt.ylim(0.0, 1.1)
#         plt.title(f'DS2 Accel ROC (anomaly sweep, gap={gap}, centroidZ_thr={cz_thr})')
#         plt.xlabel('Number of False Alarms')
#         plt.ylabel('True Fall Detection Rate')
#         plt.legend(loc='lower right', fontsize='small')
#         plt.tight_layout()
#         plt.show()


# ----------------------------------------------------------------------------

# Cell 63
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: classifier (accel-only / mvp-only / both / neither) — prereqs: SETUP + Toolkit (31a) =====
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     drp = ensure_selected('drop', gap)
#     acc = ensure_selected('velocity_weight+accel_extrapolation+accel_gate', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     dcfg = drp['F1'][0]
#     vcfg = velo['F1'][0]
#     acfg = acc['F1'][0]
#     print(f"drop  (F1 top1): {cfg_full_label(dcfg)}")
#     print(f"vel   (F1 top1): {cfg_full_label(vcfg)}")
#     print(f"accel (F1 top1): {cfg_full_label(acfg)}")

#     drop_dets, drop_tp, drop_fp, drop_fn = run_config(HVRAE_loss_history, dcfg)
#     vel_dets, vel_tp, vel_fp, vel_fn = run_config(HVRAE_loss_history, vcfg)
#     acc_dets, acc_tp, acc_fp, acc_fn = run_config(HVRAE_loss_history, acfg)
#     vel_s, acc_s = set(vel_tp), set(acc_tp)

#     accel_only, mvp_only, both_tp, neither = [], [], [], []
#     for idx in range(len(gt_start_falls)):
#         ia, iv = idx in acc_s, idx in vel_s
#         entry = (idx, int(gt_start_falls[idx]))
#         if ia and not iv: accel_only.append(entry)
#         elif iv and not ia: mvp_only.append(entry)
#         elif ia and iv: both_tp.append(entry)
#         else: neither.append(entry)
#     print(f"\nAccel-only TP: {len(accel_only)} -> {accel_only}")
#     print(f"MVP-only TP:   {len(mvp_only)} -> {mvp_only}")
#     print(f"Both TP:       {len(both_tp)} -> {both_tp}")
#     print(f"Neither:       {len(neither)} -> {neither}")
#     print(f"\ndrop:     {len(drop_tp)} TP / {len(drop_fp)} FP / {len(drop_fn)} FN")
#     print(f"velocity: {len(vel_tp)} TP / {len(vel_fp)} FP / {len(vel_fn)} FN")
#     print(f"accel:    {len(acc_tp)} TP / {len(acc_fp)} FP / {len(acc_fn)} FN")

#     # Sample plot: only an accel-only fall (skip if none — nothing to showcase).
#     if accel_only:
#         rep_hit = int(gt_start_falls[accel_only[0][0]])
#         print(f"\nSample accel-only fall {rep_hit}:")
#         print(f"   velocity: {cfg_full_label(vcfg)}")
#         print(f"   accel:    {cfg_full_label(acfg)}")
#         specs = [dict(label='velocity_weight', cfg=vcfg, color='green', az=None),
#                  dict(label='accel_extrap', cfg=acfg, color='magenta', az=centroidAz_history)]
#         plot_compare_fall(rep_hit, rep_hit - prediction_gap, specs, 'F1', gt_label='gt_start_fall',
#                           title=f"Accel-only fall {rep_hit} (velocity vs accel)")
#     else:
#         print(f"\nNo accel-only fall at gap={gap} — skipping sample plot.")


# ----------------------------------------------------------------------------

# Cell 64
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: MVP (velocity) vs Accel demo — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # Plots both methods' effective anomaly thresholds, predicted heights (1st-order velocity, 2nd-order
# # accel), pattern-window lines, and the acceleration trace. Thresholds/heights are illustrative.
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     acc = ensure_selected('velocity_weight+accel_extrapolation+accel_gate', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     vcfg = velo['F1'][0]
#     acfg = acc['F1'][0]
#     vel_dets, vel_tp, _, _ = run_config(HVRAE_loss_history, vcfg)
#     acc_dets, acc_tp, _, _ = run_config(HVRAE_loss_history, acfg)

#     accel_extra = sorted(set(acc_tp) - set(vel_tp))   # accel-only falls (caught by accel, missed by MVP)
#     if accel_extra:
#         DEMO_FALL_IDX = accel_extra[0]
#         gt_hit = int(gt_start_falls[DEMO_FALL_IDX])
#         end_win = gt_hit - prediction_gap
#         vel_near = sorted([d for d in vel_dets if gt_hit - 30 <= d <= gt_hit + 30])
#         acc_near = sorted([d for d in acc_dets if gt_hit - 30 <= d <= gt_hit + 30])
#         ev = effective_anomaly_thr(vcfg, end_win)
#         ea = effective_anomaly_thr(acfg, end_win, centroidAz_history)
#         pv = predicted_height(vcfg, end_win)
#         pa = predicted_height(acfg, end_win, centroidAz_history)
#         print(f"Demo accel-only fall {gt_hit} (gap={prediction_gap})")
#         print(f"  velocity (F1 top1): {cfg_full_label(vcfg)}")
#         print(f"     first det: {vel_near[0] if vel_near else 'none'}, eff_thr={ev:.3f}, predicted Z={pv[1]:.3f} m")
#         print(f"  accel    (F1 top1): {cfg_full_label(acfg)}")
#         print(f"     first det: {acc_near[0] if acc_near else 'none'}, eff_thr={ea:.3f}, predicted Z={pa[1]:.3f} m")
#         specs = [dict(label='velocity_weight', cfg=vcfg, color='green', az=None),
#                  dict(label='accel_extrap', cfg=acfg, color='magenta', az=centroidAz_history)]
#         plot_compare_fall(gt_hit, end_win, specs, 'F1', gt_label='gt_start_fall',
#                           title=f"MVP (velocity, 1st-order) vs Accel (2nd-order) — accel-only fall {gt_hit}",
#                           save_path=os.path.join(project_path, 'data', 'DS2', 'accel_demo.png'))
#     else:
#         print(f"No accel-only fall at gap={gap} — skipping demo plot.")


# ----------------------------------------------------------------------------

# Cell 65
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: accel <-> velocity (TP/FN) — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# config_results_av = {}
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     acc = ensure_selected('velocity_weight+accel_extrapolation+accel_gate', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     config_results_av[gap] = compare_pair('accel_extrap', acc, centroidAz_history, 'velocity_weight', velo, None)
#     report_tpfn(config_results_av[gap], 'accel_extrap', centroidAz_history, 'magenta', 'velocity_weight', None, 'green')


# ----------------------------------------------------------------------------

# Cell 66
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: accel <-> velocity (FP) — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # Self-contained: re-derives the comparison via ensure_selected (does not depend on the TP/FN cell).
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     acc = ensure_selected('velocity_weight+accel_extrapolation+accel_gate', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     res = compare_pair('accel_extrap', acc, centroidAz_history, 'velocity_weight', velo, None)
#     report_fp(res, 'accel_extrap', centroidAz_history, 'magenta', 'velocity_weight', None, 'green')


# ----------------------------------------------------------------------------

# Cell 67
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: accel_weight_thr <-> velocity — prereqs: SETUP (cells 1-10) + Toolkit (31a) =====
# # accel_weight_thr = velocity detection + a weighted-anomaly threshold = PRODUCT of velocity's drop-ratio
# # weight and an acceleration-severity weight (1 + scale_accel*sev_az), sev_az from min(Az) over the
# # detection pattern. Velocity factor is fixed to velocity's per-F best; the accel factor is swept (handled
# # inside ensure_selected('velocity_weight+accel_weight', gap)).
# config_results_awt = {}
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     awt = ensure_selected('velocity_weight+accel_weight', gap)
#     print(f"\n################  GAP = {gap}  ################")

#     # Az-window diagnostic: does a fall-like (downward) Az land in the weighted-anomaly's reach?
#     n_fall_like = 0
#     for F in [int(f) for f in gt_start_falls]:
#         lo = max(0, F - 5 - 9); hi = min(len(centroidAz_history), F - gap + 1)
#         if hi <= lo:
#             continue
#         amin = min(centroidAz_history[lo:hi])
#         sev = min(1.0, max(0.0, -min(max(amin, -9.8), 0.0) / 9.8))
#         if sev >= 0.2:
#             n_fall_like += 1
#     print(f"  Az-window diagnostic: {n_fall_like}/{len(gt_start_falls)} GT falls show a fall-like trough "
#           f"(sev_az >= 0.2) within the weighted-anomaly window — if low, accel can't help by construction.")

#     print_top3('accel_weight', awt)
#     print_top3('velocity_weight', velo)
#     config_results_awt[gap] = compare_pair('accel_weight', awt, centroidAz_history,
#                                            'velocity_weight', velo, None)
#     report_tpfn(config_results_awt[gap], 'accel_weight', centroidAz_history, 'teal',
#                 'velocity_weight', None, 'green')
#     report_fp(config_results_awt[gap], 'accel_weight', centroidAz_history, 'teal',
#               'velocity_weight', None, 'green')


# ----------------------------------------------------------------------------

# Cell 68
# [PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim for reference. Uncomment to run.]
# # ===== SECTION: clf_weight <-> velocity_weight (eval + lead-time) — prereqs: SETUP + Toolkit (31a) + clf_weight classifier cell =====
# # velocity_weight+clf_weight = velocity detection + effective-anomaly threshold = PRODUCT of velocity's
# # drop-ratio weight and a clf onset-probability weight (1 + scale_clf*clf_score). Velocity
# # factor pinned to velocity's per-F best; the clf factor is swept (inside ensure_selected). Reports the
# # per-TP lead-time and an event-level bootstrap TPR CI (the earliness evidence).
# assert 'clf_score_history' in globals(), "run the clf_weight classifier cell first (it defines clf_score_history)"

# def _lead_tpr_ci(cfg, gap, n_boot=2000, seed=0):
#     """Per-TP lead-time (frames before impact) + event-level bootstrap TPR 95% CI for one config."""
#     dets, tp, fp, fn = run_config(HVRAE_loss_history, cfg)
#     Fs = [int(x) for x in gt_start_falls]
#     tp_set = set(tp)
#     caught = np.array([1.0 if k in tp_set else 0.0 for k in range(len(Fs))])
#     leads = []
#     for k in tp_set:
#         ok, lead = lead_time_for_fall(dets, Fs[k], calc)   # window read from calc (lower_bound, prediction_gap)
#         if ok:
#             leads.append(lead)
#     leads = np.array(leads, dtype=float)
#     rng = np.random.default_rng(seed)
#     boot = np.array([caught[rng.integers(0, len(caught), len(caught))].mean() for _ in range(n_boot)])
#     ci = np.percentile(boot, [2.5, 97.5])
#     return dict(tp=len(tp), fp=len(fp), fn=len(fn), tpr=float(caught.mean()), ci=ci,
#                 lead_mean=(float(leads.mean()) if len(leads) else float('nan')),
#                 lead_med=(float(np.median(leads)) if len(leads) else float('nan')),
#                 lead_rng=((float(leads.min()), float(leads.max())) if len(leads) else (float('nan'), float('nan'))),
#                 n_lead=len(leads))

# config_results_clf = {}
# for gap in GAPS:
#     velo = ensure_selected('velocity_weight', gap)
#     clfm = ensure_selected('velocity_weight+clf_weight', gap)
#     print(f"\n################  GAP = {gap}  ################")
#     print_top3('velocity_weight+clf_weight', clfm)
#     print_top3('velocity_weight', velo)

#     # earliness: lead-time distribution + event-level bootstrap TPR CI at each method's F1-top-1 config
#     print("  --- lead-time (frames before impact) + event-level bootstrap TPR 95% CI [F1-top1] ---")
#     for lbl, top in [('velocity_weight', velo), ('velocity_weight+clf_weight', clfm)]:
#         s = _lead_tpr_ci(top['F1'][0], gap)
#         print(f"  [{lbl:26s}] TP={s['tp']:2d} FP={s['fp']:2d} FN={s['fn']:2d}  "
#               f"TPR={s['tpr']:.3f} (CI {s['ci'][0]:.3f}-{s['ci'][1]:.3f})  "
#               f"lead frames: mean={s['lead_mean']:.2f} med={s['lead_med']:.2f} "
#               f"range=[{s['lead_rng'][0]:.0f},{s['lead_rng'][1]:.0f}] (n={s['n_lead']})")

#     config_results_clf[gap] = compare_pair('clf_weight', clfm, None, 'velocity_weight', velo, None)
#     report_tpfn(config_results_clf[gap], 'clf_weight', None, 'purple', 'velocity_weight', None, 'green')
#     report_fp(config_results_clf[gap], 'clf_weight', None, 'purple', 'velocity_weight', None, 'green')