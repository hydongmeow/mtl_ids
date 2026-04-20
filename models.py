import optuna
import tensorflow as tf
from tensorflow.keras import models, layers, activations, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.metrics import Precision, Recall, FalsePositives
import optuna
from sklearn.preprocessing import Normalizer, LabelEncoder, StandardScaler, OneHotEncoder,Binarizer
from keras import callbacks
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from keras import initializers, regularizers
from layers_ import *

def create_expert_model(input_dim, blocks=2, units=128, dropout=0.3, pool_list=[1, 2, 4, 6, 8, 16, 20]):
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim, 1)))
    for _ in range(1, blocks):
        model.add(layers.Convolution1D(units, 3, padding='same', activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPool1D(pool_size=2))
    model.add(layers.Convolution1D(units, 3, padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    # Adding the Spatial Pyramid Pooling layer
    model.add(SpatialPyramidPooling1D(pool_list=pool_list))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(128, activation='relu'))
    return model

# A hard parameter-sharing model as a baseline
def hard_mtl_model(input_dim, blocks=2, units=128, dropout=0.1, pool=[1, 2, 4, 6, 8], classes=2):
    """
    Hard parameter sharing MTL model:
    - Shared backbone: repeated blocks + SPP + Dropout
    - Branch A: Multi-class classification (softmax, classes number of categories)
    - Branch B: Binary classification (sigmoid, 1 output)
    """
    # Shared input
    inputs = layers.Input(shape=(input_dim, 1))

    # Shared convolutional blocks
    x = layers.Convolution1D(units, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(pool_size=2)(x)

    for _ in range(1, blocks):
        x = layers.Convolution1D(units, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool1D(pool_size=2)(x)

    # Shared SPP + Dropout
    x = SpatialPyramidPooling1D(pool_list=pool)(x)
    x = layers.Dropout(dropout)(x)

    # ----- Branch 1: Multi-class classification -----
    x1 = layers.Dense(128, activation='relu')(x)
    output_multi = layers.Dense(classes, activation='softmax', name='multi_output')(x1)

    # ----- Branch 2: Binary classification -----
    x2 = layers.Dense(128, activation='relu')(x)
    output_binary = layers.Dense(1, activation='sigmoid', name='binary_output')(x2)

    # Create the model with two outputs
    model = Model(inputs=inputs, outputs=[output_multi, output_binary])

    # Compile with two losses and metrics
    model.compile(
        optimizer='adam',
        loss={
            'multi_output': 'categorical_crossentropy',
            'binary_output': 'binary_crossentropy'
        },
        metrics={
            'multi_output': ['accuracy', tf.keras.metrics.Precision(),
                             tf.keras.metrics.Recall(), tf.keras.metrics.FalsePositives()],
            'binary_output': ['accuracy', tf.keras.metrics.Precision(),
                              tf.keras.metrics.Recall(), tf.keras.metrics.FalsePositives()]
        }
    )

    print(f"Spatial CNN MTL model - Total layers: {len(model.layers)}, "
          f"Total parameters: {model.count_params():,}")
    return model

# A regularizer-based soft parameter-sharing model
def create_multitask_learning_model(input_dim, num_tasks, task_units, task_blocks, pool_list, task_output_list):
    # Create multiple expert models
    expert_models = [create_expert_model(input_dim, blocks=task_blocks, units=task_units, pool_list=pool_list) for _ in range(num_tasks)]

    # Apply soft parameter sharing regularizer
    soft_sharing_reg = SoftParameterSharingRegularizer(expert_models[0], expert_models[1])
    for expert_model in expert_models[1:]:
        for layer in expert_model.layers:
            if hasattr(layer, 'kernel_regularizer'):
                layer.kernel_regularizer = soft_sharing_reg

    # Create task-specific classifiers
    task_classifiers = []
    for i, (expert_model, num_units) in enumerate(zip(expert_models, task_output_list)):
    # Add a dropout layer before the output layer
        dropout_output = layers.Dropout(rate=0.2)(expert_model.output)  # Adjust the dropout rate as needed

        if num_units == 1:  # Binary classification task
            task_classifiers.append(layers.Dense(num_units, activation='sigmoid', name=f'task_{i}')(dropout_output))
        else:  # Multi-class classification task
            task_classifiers.append(layers.Dense(num_units, activation='softmax', name=f'task_{i}')(dropout_output))

    # Create the multi-task model
    inputs = [model.input for model in expert_models]
    outputs = task_classifiers
    multitask_model = models.Model(inputs=inputs, outputs=outputs)

    return multitask_model

# A gated-sharing-based soft parameter-sharing model
def w_multitask_learning_model(input_dim, num_tasks, task_units, task_blocks, pool_list, task_output_list):
    # Create multiple expert models
    expert_models = [create_expert_model(input_dim, blocks=task_blocks, units=task_units, pool_list=pool_list) for _ in
                     range(num_tasks)]

    # Apply soft parameter sharing using WeightedAverageLayer
    shared_layer = WeightedAverageLayer(num_inputs=num_tasks)
    shared_outputs = [shared_layer([model.output for model in expert_models])] * num_tasks

    ## Create task-specific classifiers
    task_classifiers = []
    for i, (shared_output, num_units) in enumerate(zip(shared_outputs, task_output_list)):
        # Add dropout layer
        dropout = layers.Dropout(0.2)(shared_output)

        if num_units == 1:  # Binary classification task
            task_classifiers.append(layers.Dense(num_units, activation='sigmoid', name=f'task_{i}')(dropout))
        else:  # Multi-class classification task
            task_classifiers.append(layers.Dense(num_units, activation='softmax', name=f'task_{i}')(dropout))

    # Create the multi-task model
    inputs = [model.input for model in expert_models]
    outputs = task_classifiers
    multitask_model = models.Model(inputs=inputs, outputs=outputs)

    return multitask_model