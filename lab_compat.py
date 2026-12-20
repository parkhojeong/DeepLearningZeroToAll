"""Shared TensorFlow 2 replacements for the root TF1 graph-mode labs."""

from types import SimpleNamespace

import numpy as np
import tensorflow.compat.v1 as tf


class _Split:
    """Expose the original MNIST split and shuffled mini-batch interface."""

    def __init__(self, images, labels):
        self.num_examples = len(labels)
        self.images = images.reshape(-1, 784).astype(np.float32) / 255.0
        self.labels = np.eye(10, dtype=np.float32)[labels]
        self._order = np.arange(self.num_examples)
        self._index = 0

    def next_batch(self, size):
        if not 0 < size <= self.num_examples:
            raise ValueError("Batch size must fit in the dataset")
        if self._index == 0:
            np.random.shuffle(self._order)
        end = self._index + size
        indices = self._order[self._index:end]
        if end > self.num_examples:
            remaining = end - self.num_examples
            indices = indices.copy()
            np.random.shuffle(self._order)
            indices = np.concatenate([indices, self._order[:remaining]])
        self._index = end % self.num_examples
        return self.images[indices], self.labels[indices]


def load_mnist():
    """Keep the tutorial's 55k/5k/10k split and one-hot labels."""
    (x, y), (test_x, test_y) = tf.keras.datasets.mnist.load_data()
    return SimpleNamespace(
        train=_Split(x[5000:], y[5000:]),
        validation=_Split(x[:5000], y[:5000]),
        test=_Split(test_x, test_y),
    )


def sequence_loss(logits, targets, weights):
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(
        logits=logits, labels=tf.cast(targets, tf.int32))
    weights = tf.cast(weights, losses.dtype)
    return tf.math.divide_no_nan(tf.reduce_sum(losses * weights), tf.reduce_sum(weights))


def dropout(inputs, rate, training):
    """Keras 3 dropout cannot use a symbolic Python boolean."""
    return tf.cond(training, lambda: tf.nn.dropout(inputs, rate=rate),
                   lambda: tf.identity(inputs))


def batch_normalization(inputs, training, decay=0.99):
    """Batch normalization for dense layers with a TF1 training placeholder."""
    width = inputs.shape.as_list()[-1]
    with tf.variable_scope("batch_norm"):
        beta = tf.get_variable("beta", [width], initializer=tf.zeros_initializer())
        gamma = tf.get_variable("gamma", [width], initializer=tf.ones_initializer())
        mean = tf.get_variable("mean", [width], trainable=False, initializer=tf.zeros_initializer())
        variance = tf.get_variable("variance", [width], trainable=False, initializer=tf.ones_initializer())
        batch_mean, batch_var = tf.nn.moments(inputs, axes=[0])
        for moving, value in ((mean, batch_mean), (variance, batch_var)):
            update = tf.assign(moving, decay * moving + (1 - decay) * value)
            tf.add_to_collection(tf.GraphKeys.UPDATE_OPS, update)
        mu, var = tf.cond(training, lambda: (batch_mean, batch_var),
                          lambda: (mean.read_value(), variance.read_value()))
        return tf.nn.batch_normalization(inputs, mu, var, beta, gamma, 1e-3)
