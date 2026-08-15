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

# Cell 7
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

# Cell 8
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

# Cell 9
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

# Cell 10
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

# Cell 11
# ===== SETUP: knob grids + fbeta (TRIMMED) =====
# All that survives of the old comparison toolkit: the knob grids `lofo_knob_grid` sweeps, and `fbeta`
# (referenced by §29's flow_score when metric='f1'). The selection/plot/report helpers it used to define
# (run_config, compare_pair, report_tpfn/fp, ensure_selected, select_top_configs, plot_compare_fall, ...)
# were removed with the exploratory sections that called them -- nothing in the §32 flow uses them.

F_CZ_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]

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


# ----------------------------------------------------------------------------

# Cell 12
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

# Cell 13
# ===== SETUP: knob-grid builder + detector score pass (TRIMMED from the LOFO selector cell) =====
# §29/§32/§34 reuse exactly three things from the old LOFO selector: the knob-grid builder
# (lofo_knob_grid), the detect_falls(return_scores=True) wrapper (lofo_scores + _lofo_kwargs), and the
# threshold grid (_THR_GRID, which §29 aliases as EVAL_THR_GRID). The leave-one-fall-out protocol itself
# (run_lofo / lofo_select / lofo_calibrate / _tpr_lead / _fp_at / _wilson / _GPF / LOFO_BUDGET) is gone.
# The 'lofo_' names are historical and impose no folding -- these are folding-agnostic utilities.

# ===== SECTION: LOFO selector (honest within-DS2 config selection) — prereqs: SETUP + comparison-toolkit + clf_weight classifier cell =====
# Leave-One-Fall-Out over DS2's GT falls under an absolute <=3 FP-cluster budget (out-of-fold). Per fold
# the FULL selection (coarse knob sweep + per-fold FP-budget threshold calibration + tiebreaks) runs on
# the OTHER falls only; the chosen config is then scored on the held-out fall. OOF-TPR is the honest
# headline (NEVER the shipped config's all-50 TPR). anomaly_thr is calibrated per fold on the
# np.arange(0,10,0.1) grid (NOT swept; NOT clamped to the legacy 0.2..2.0 grid). Velocity is swept
# jointly (never pinned). Reuses detect_falls(return_scores=True), find_tpfpfn, lead_time_for_fall.
import collections

_THR_GRID   = np.arange(0.0, 10.0, 0.1)  # SAME grid as cal_roc_anomaly; calibrated thr snaps here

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


# ----------------------------------------------------------------------------

# Cell 14
# ===== SETUP: knob-grid map for config canonicalization (TRIMMED) =====
# Only _KNOB_GRIDS survives: _canon_knob snaps a winning config's knobs onto these grids so
# aggregate_mode can take the MODE of the per-fold winners (used by §34). The old return_scores
# cross-check and the LOFO_CACHE / lofo_cached machinery were removed with the LOFO protocol.

_KNOB_GRIDS = {'centroidZ_thr': F_CZ_GRID, 'scale': F_SCALE_GRID_FINE, 'power': F_POWER_GRID_FINE,
               'scale_accel': F_SCALE_GRID_FINE, 'scale_clf': F_SCALE_GRID_FINE}


# ----------------------------------------------------------------------------

# Cell 15
# ===== SETUP: MODE-of-fold-winners aggregation (TRIMMED from the LOFO shipping cell) =====
# §34 freezes each method to the MODE of §32's per-fold winning configs, so only aggregate_mode and its
# helpers (snap_to_grid / _knob_only / _canon_knob) are needed. The LOFO shipping report
# (lofo_ship / report_ship / print_fold_winners / print_cluster_diagnostic) is gone.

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


# ----------------------------------------------------------------------------

# Cell 16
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

# Cell 17
# ===== SETUP: ROC helpers for §34 (TRIMMED from §31) =====
# §34 reuses §31's four display helpers: _pauc (partial AUC over FP<=_FPMAX), _fmt_knob (config label),
# _FPMAX (x-axis cap) and _eval_cmap (curve colours). §31's own 8 swept-threshold ROC figures were
# removed -- §32/§34 are the fixed-operating-point evaluation.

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


# ----------------------------------------------------------------------------

# Cell 18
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

# Cell 19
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

# Cell 20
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

# Cell 21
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