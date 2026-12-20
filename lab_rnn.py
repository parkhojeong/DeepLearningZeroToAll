"""TF1 cells for dynamic_rnn, whose public cell aliases disappeared in Keras 3."""

try:
    from tensorflow.compat.v1.nn.rnn_cell import BasicLSTMCell, BasicRNNCell, LSTMCell, MultiRNNCell
except ImportError:
    from tensorflow.python.keras.layers.legacy_rnn.rnn_cell_impl import (
        BasicLSTMCell, BasicRNNCell, LSTMCell, MultiRNNCell,
    )
