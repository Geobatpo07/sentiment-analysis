import numpy as np

import src.project as p1


def equals(x, y):
    if type(y) == np.ndarray:
        return (x == y).all()
    return x == y


def check_real(f, exp_res, *args):
    res = f(*args)
    assert np.isreal(res), f"does not return a real number, type: {type(res)}"
    assert res == exp_res, f"incorrect answer. Expected {exp_res}, got: {res}"


def check_tuple(f, exp_res, *args, **kwargs):
    res = f(*args, **kwargs)
    assert type(res) == tuple, f"does not return a tuple, type: {type(res)}"
    assert len(res) == len(exp_res), \
        f"expected a tuple of size {len(exp_res)} but got tuple of size {len(res)}"
    assert all(equals(x, y) for x, y in zip(res, exp_res)), \
        f"incorrect answer. Expected {exp_res}, got: {res}"


def check_array(f, exp_res, *args):
    res = f(*args)
    assert type(res) == np.ndarray, f"does not return a numpy array, type: {type(res)}"
    assert len(res) == len(exp_res), \
        f"expected an array of shape {exp_res.shape} but got array of shape {res.shape}"
    assert all(equals(x, y) for x, y in zip(res, exp_res)), \
        f"incorrect answer. Expected {exp_res}, got: {res}"


def check_list(f, exp_res, *args):
    res = f(*args)
    assert type(res) == list, f"does not return a list, type: {type(res)}"
    assert len(res) == len(exp_res), \
        f"expected a list of size {len(exp_res)} but got list of size {len(res)}"
    assert all(equals(x, y) for x, y in zip(res, exp_res)), \
        f"incorrect answer. Expected {exp_res}, got: {res}"


def test_get_order():
    check_list(p1.get_order, [0], 1)
    check_list(p1.get_order, [1, 0], 2)


def test_hinge_loss_single():
    feature_vector = np.array([1, 2])
    label, theta, theta_0 = 1, np.array([-1, 1]), -0.2
    exp_res = 1 - 0.8
    check_real(p1.hinge_loss_single, exp_res, feature_vector, label, theta, theta_0)


def test_hinge_loss_full():
    feature_matrix = np.array([[1, 2], [1, 2]])
    labels, theta, theta_0 = np.array([1, 1]), np.array([-1, 1]), -0.2
    exp_res = 1 - 0.8
    check_real(p1.hinge_loss_full, exp_res, feature_matrix, labels, theta, theta_0)


def test_perceptron_single_update():
    feature_vector = np.array([1, 2])
    label, theta, theta_0 = 1, np.array([-1, 1]), -1.5
    exp_res = (np.array([0, 3]), -0.5)
    check_tuple(p1.perceptron_single_step_update, exp_res, feature_vector, label, theta, theta_0)

    # boundary case
    feature_vector = np.array([1, 2])
    label, theta, theta_0 = 1, np.array([-1, 1]), -1
    exp_res = (np.array([0, 3]), 0)
    check_tuple(p1.perceptron_single_step_update, exp_res, feature_vector, label, theta, theta_0)


def test_perceptron():
    feature_matrix = np.array([[1, 2]])
    labels = np.array([1])
    T = 1
    exp_res = (np.array([1, 2]), 1)
    check_tuple(p1.perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2], [-1, 0]])
    labels = np.array([1, 1])
    T = 1
    exp_res = (np.array([0, 2]), 2)
    check_tuple(p1.perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2]])
    labels = np.array([1])
    T = 2
    exp_res = (np.array([1, 2]), 1)
    check_tuple(p1.perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2], [-1, 0]])
    labels = np.array([1, 1])
    T = 2
    exp_res = (np.array([0, 2]), 2)
    check_tuple(p1.perceptron, exp_res, feature_matrix, labels, T)


def test_average_perceptron():
    feature_matrix = np.array([[1, 2]])
    labels = np.array([1])
    T = 1
    exp_res = (np.array([1, 2]), 1)
    check_tuple(p1.average_perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2], [-1, 0]])
    labels = np.array([1, 1])
    T = 1
    exp_res = (np.array([-0.5, 1]), 1.5)
    check_tuple(p1.average_perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2]])
    labels = np.array([1])
    T = 2
    exp_res = (np.array([1, 2]), 1)
    check_tuple(p1.average_perceptron, exp_res, feature_matrix, labels, T)

    feature_matrix = np.array([[1, 2], [-1, 0]])
    labels = np.array([1, 1])
    T = 2
    exp_res = (np.array([-0.25, 1.5]), 1.75)
    check_tuple(p1.average_perceptron, exp_res, feature_matrix, labels, T)


def test_pegasos_single_update():
    feature_vector = np.array([1, 2])
    label, theta, theta_0 = 1, np.array([-1, 1]), -1.5
    L = 0.2
    eta = 0.1
    exp_res = (np.array([-0.88, 1.18]), -1.4)
    check_tuple(p1.pegasos_single_step_update, exp_res, feature_vector, label, L, eta, theta, theta_0)

    # boundary case
    feature_vector = np.array([1, 1])
    label, theta, theta_0 = 1, np.array([-1, 1]), 1
    L = 0.2
    eta = 0.1
    exp_res = (np.array([-0.88, 1.08]), 1.1)
    check_tuple(p1.pegasos_single_step_update, exp_res, feature_vector, label, L, eta, theta, theta_0)

    feature_vector = np.array([1, 2])
    label, theta, theta_0 = 1, np.array([-1, 1]), -2
    L = 0.2
    eta = 0.1
    exp_res = (np.array([-0.88, 1.18]), -1.9)
    check_tuple(p1.pegasos_single_step_update, exp_res, feature_vector, label, L, eta, theta, theta_0)


def test_pegasos():
    feature_matrix = np.array([[1, 2]])
    labels = np.array([1])
    T = 1
    L = 0.2
    exp_res = (np.array([1, 2]), 1)
    check_tuple(p1.pegasos, exp_res, feature_matrix, labels, T, L)

    feature_matrix = np.array([[1, 1], [1, 1]])
    labels = np.array([1, 1])
    T = 1
    L = 1
    exp_res = (np.array([1 - 1 / np.sqrt(2), 1 - 1 / np.sqrt(2)]), 1)
    check_tuple(p1.pegasos, exp_res, feature_matrix, labels, T, L)


def test_classify():
    feature_matrix = np.array([[1, 1], [1, 1], [1, 1]])
    theta = np.array([1, 1])
    theta_0 = 0
    exp_res = np.array([1, 1, 1])
    check_array(p1.classify, exp_res, feature_matrix, theta, theta_0)

    # boundary case
    feature_matrix = np.array([[-1, 1]])
    theta = np.array([1, 1])
    theta_0 = 0
    exp_res = np.array([-1])
    check_array(p1.classify, exp_res, feature_matrix, theta, theta_0)


def test_classifier_accuracy():
    train_feature_matrix = np.array([[1, 0], [1, -1], [2, 3]])
    val_feature_matrix = np.array([[1, 1], [2, -1]])
    train_labels = np.array([1, -1, 1])
    val_labels = np.array([-1, 1])
    exp_res = 1, 0
    T = 1
    check_tuple(
        p1.classifier_accuracy, exp_res,
        p1.perceptron, train_feature_matrix, val_feature_matrix, train_labels, val_labels, T=T)

    T = 1
    L = 0.2
    check_tuple(
        p1.classifier_accuracy, exp_res,
        p1.pegasos, train_feature_matrix, val_feature_matrix, train_labels, val_labels, T=T, L=L)


def test_bag_of_words():
    texts = [
        "He loves to walk on the beach",
        "There is nothing better"]

    res = p1.bag_of_words(texts)
    assert type(res) == dict, f"does not return a dict, type: {type(res)}"

    vals = sorted(res.values())
    exp_vals = list(range(len(res.keys())))
    assert vals == exp_vals, f"wrong set of indices. Expected: {exp_vals} got {vals}"

    keys = sorted(res.keys())
    exp_keys = ['beach', 'better', 'he', 'is', 'loves', 'nothing', 'on', 'the', 'there', 'to', 'walk']
    stop_keys = ['beach', 'better', 'loves', 'nothing', 'walk']

    assert keys == exp_keys or keys == stop_keys, (
        f"keys are missing: {[k for k in stop_keys if k not in keys]} "
        f"or unexpected: {[k for k in keys if k not in exp_keys]}")


def test_extract_bow_feature_vectors():
    texts = [
        "He loves her ",
        "He really really loves her"]
    keys = ["he", "loves", "her", "really"]
    dictionary = {k: i for i, k in enumerate(keys)}
    exp_res = np.array(
        [[1, 1, 1, 0],
         [1, 1, 1, 1]])
    non_bin_res = np.array(
        [[1, 1, 1, 0],
         [1, 1, 1, 2]])

    res = p1.extract_bow_feature_vectors(texts, dictionary)

    assert type(res) == np.ndarray, f"does not return a numpy array, type: {type(res)}"
    assert len(res) == len(exp_res), \
        f"expected an array of shape {exp_res.shape} but got array of shape {res.shape}"

    assert (res == exp_res).all() or (res == non_bin_res).all(), "unexpected feature matrix"
