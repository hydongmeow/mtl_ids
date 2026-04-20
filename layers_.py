from keras.layers import Layer
from keras import models, layers
import tensorflow.keras.backend as K
import tensorflow as tf
from tensorflow.keras.initializers import Constant

class SpatialPyramidPooling1D(Layer):
    def __init__(self, pool_list, **kwargs):
        self.pool_list = pool_list
        self.num_outputs_per_channel = sum(pool_list)
        super(SpatialPyramidPooling1D, self).__init__(**kwargs)

    def build(self, input_shape):
        self.nb_channels = input_shape[1]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.nb_channels * self.num_outputs_per_channel)

    def call(self, x, mask=None):
        input_length = K.shape(x)[2]
        length = [K.cast(input_length, 'float32') / i for i in self.pool_list]

        outputs = []
        for pool_num, num_pool_regions in enumerate(self.pool_list):
            for j in range(num_pool_regions):
                start_idx = j * length[pool_num]
                end_idx = j * length[pool_num] + length[pool_num]

                start_idx = K.cast(K.round(start_idx), 'int32')
                end_idx = K.cast(K.round(end_idx), 'int32')

                # Use K.max to perform max pooling on the defined segment
                x_segment = x[:, :, start_idx:end_idx]
                pooled_val = K.max(x_segment, axis=2)
                outputs.append(pooled_val)

        # Concatenate pooled outputs along the channel dimension
        final_output = K.concatenate(outputs, axis=1)
        return final_output

def soft_parameter_sharing_regularizer(weight_matrix_1, weight_matrix_2):
    return tf.reduce_mean(tf.square(weight_matrix_1 - weight_matrix_2))

class SoftParameterSharingRegularizer(tf.keras.regularizers.Regularizer):
    def __init__(self, model1, model2):
        self.model1 = model1
        self.model2 = model2

    def __call__(self, x):
        reg = 0.0
        for layer1, layer2 in zip(self.model1.layers, self.model2.layers):
            if hasattr(layer1, 'kernel') and hasattr(layer2, 'kernel'):
                reg += soft_parameter_sharing_regularizer(layer1.kernel, layer2.kernel)
        return reg

class WeightedAverageLayer(Layer):
    def __init__(self, num_inputs, **kwargs):
        super(WeightedAverageLayer, self).__init__(**kwargs)
        self.num_inputs = num_inputs

    def build(self, input_shape):
        # Initialize weights as equal and trainable, rename to 'avg_weights'
        self.avg_weights = self.add_weight(name='avg_weights',
                                           shape=(self.num_inputs,),
                                           initializer=Constant(1.0 / self.num_inputs),
                                           trainable=True)

    def call(self, inputs):
        # Ensure that avg_weights sum to 1 using softmax
        weights_normalized = tf.nn.softmax(self.avg_weights)

        # Calculate weighted average
        weighted_sum = 0
        for i in range(self.num_inputs):
            weighted_sum += weights_normalized[i] * inputs[i]

        return weighted_sum

    def compute_output_shape(self, input_shape):
        return input_shape[0]

    def get_config(self):
        config = super(WeightedAverageLayer, self).get_config()
        config.update({'num_inputs': self.num_inputs})
        return config