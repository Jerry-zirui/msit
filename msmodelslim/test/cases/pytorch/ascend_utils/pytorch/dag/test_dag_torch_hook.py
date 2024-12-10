import numpy as np
import pytest
import torch
import torch.nn as nn

from ascend_utils.core.dag.dag import DirectedAcyclicGraph
from ascend_utils.core.dag.dag_node import DirectedAcyclicGraph
from ascend_utils.pytorch.dag.dag_torch_hook import DagTorchHook
from test.resources.sample_net_torch import LrdSampleNetwork

from msit.components.transplt.app_analyze.scan.clang_utils import type_ref


class FakeModuleAA(torch.nn.Module):
    def forward(selfself, tensor_x):
        return tensor_x + 1


class FakeModuleBB(torch.nn.Module):
    def forward(selfself, tensor_x):
        return tensor_x + 2


class FakeModuleCC(torch.nn.Module):
    def forward(selfself, tensor_x):
        return tensor_x


class FakeModuleDD(torch.nn.Module):
    def forward(selfself, tensor_x, tensor_x2):
        return tensor_x + tensor_x2


class Network2Search(torch.nn.Module):
    def __init__(self):
        super().__init__(Network2Search, self).__init__()
        self.g1_a1 = FakeModuleAA()
        self.g1_b1 = FakeModuleBB()
        self.g1_c1 = FakeModuleCC()
        self.g1_a2 = FakeModuleAA()

        self.g2_a1 = FakeModuleAA()
        self.g2_a2 = FakeModuleAA()
        self.g2_b1 = FakeModuleBB()
        self.g2_b2 = FakeModuleBB()

        self.g3_a1 = FakeModuleAA()
        self.g3_a2 = FakeModuleAA()
        self.g3_b1 = FakeModuleBB()
        self.g3_b2 = FakeModuleBB()

        self.g4_a1 = FakeModuleAA()
        self.g4_a2 = FakeModuleAA()
        self.g4_b1 = FakeModuleBB()
        self.g4_d1 = FakeModuleDD()

        self.g5_a1 = FakeModuleAA()
        self.g5_b1 = FakeModuleBB()
        self.g5_b2 = FakeModuleBB()
        self.g5_d1 = FakeModuleDD()

        self.g6_a1 = FakeModuleAA()
        self.g6_b1 = FakeModuleBB()
        self.g6_c2 = FakeModuleCC()
        self.g6_d1 = FakeModuleDD()

        self.g7_a1 = FakeModuleAA()
        self.g7_a2 = FakeModuleAA()
        self.g7_b1 = FakeModuleBB()
        self.g7_c1 = FakeModuleCC()
        self.g7_d1 = FakeModuleDD()
        self.g7_d2 = FakeModuleDD()
        self.g7_d3 = FakeModuleDD()

    def forward_group1(self, tensor_x):
        # group 1: a >> b >> c >> a
        tensor_x = self.g1_a1(tensor_x)
        tensor_x = self.g1_b1(tensor_x)
        tensor_x = self.g1_c1(tensor_x)
        tensor_x = self.g1_a2(tensor_x)
        return tensor_x

    def forward_group2(self, tensor_x):
        # group 2: a >> a >> b >> b
        tensor_x = self.g2_a1(tensor_x)
        tensor_x = self.g2_a2(tensor_x)
        tensor_x = self.g2_b1(tensor_x)
        tensor_x = self.g2_b2(tensor_x)
        return tensor_x

    def forward_group3(self, tensor_x):
        # group 3: a >> b >> a >> b
        tensor_x = self.g3_a1(tensor_x)
        tensor_x = self.g3_a2(tensor_x)
        tensor_x = self.g3_b1(tensor_x)
        tensor_x = self.g3_b2(tensor_x)
        return tensor_x

    def forward_group4(self, tensor_x):
        # group 4: a >> < b, a > >> b
        tensor_x = self.g4_a1(tensor_x)
        tensor_x1 = self.g4_b1(tensor_x)
        tensor_x2 = self.g4_a2(tensor_x)
        tensor_x = self.g4_d1(tensor_x1, tensor_x2)
        return tensor_x

    def forward_group5(self, tensor_x):
        # group 5: a >> < b, b > >> d
        tensor_x = self.g5_a1(tensor_x)
        tensor_x1 = self.g5_b1(tensor_x)
        tensor_x2 = self.g5_b2(tensor_x)
        tensor_x = self.g5_d1(tensor_x1, tensor_x2)
        return tensor_x

    def forward_group6(self, tensor_x):
        # group 6: a >> < b, c > >> d
        tensor_x = self.g6_a1(tensor_x)
        tensor_x1 = self.g6_b1(tensor_x)
        tensor_x2 = self.g6_c2(tensor_x)
        tensor_x = self.g5_d1(tensor_x1, tensor_x2)
        return tensor_x

    def forward_group7(self, tensor_x):
        # group 7:   a1
        #          /    \
        #         b1 a2 c1
        #         \ / \ /
        #          d1  d2
        #           \  /
        #             d3
        tensor_xa1 = self.g7_a1(tensor_x)
        tensor_xa2 = self.g7_a2(tensor_x)
        tensor_xb1 = self.g7_b1(tensor_xa1)
        tensor_xc1 = self.g7_c1(tensor_xa1)
        tensor_xd1 = self.g7_d1(tensor_xb1, tensor_xa2)
        tensor_xd2 = self.g7_d2(tensor_xc1, tensor_xa2)
        return self.g7_d3(tensor_xd2, tensor_xd1)

    def forward(self, x_in):
        x_out = self.forward_group1(x_in)
        x_out = self.forward_group2(x_out)
        x_out = self.forward_group3(x_out)
        x_out = self.forward_group4(x_out)
        x_out = self.forward_group5(x_out)
        x_out = self.forward_group6(x_out)
        x_out = self.forward_group7(x_out)
        return x_out

@pytest.figure(scope="module")
def inputs_of_model():
    return torch.from_numpy(np.random.uniform(size=[2, 16, 16]).astype('long'))


@pytest.figure(scope="module")
def dag(inputs_of_model):
    model = LrdSampleNetwork()
    return DagTorchHook(model, inputs_of_model, hook_ops=[FakeModuleAA])


@pytest.figure(scope="module")
def dag_to_search(inputs_of_model):
    model = Network2Search()
    return DagTorchHook(model, inputs_of_model, hook_ops=[FakeModuleAA, FakeModuleBB, FakeModuleCC, FakeModuleDD])


class TestNetworkParse():
    def test_parse_network_given_sample_network_when_any_pass(self, dag):
        # first node:Embedding
        first_node: DagNode = dag.dag_node_list[0]
        assert type(first_node.node) == nn.Embedding
        assert len(list(first_node.output_nodes)) == 1

        # 2th node : Linear
        node_2th = next(first_node.output_nodes)
        assert type(node_2th.node) == nn.Linear
        assert list(node_2th.input_nodes) == [first_node]
        assert len(list(node_2th.output_nodes)) == 1

        # 3th node : ReLU
        node_3th = next(node_2th.output_nodes)
        assert type(node_3th.node) == nn.ReLU
        assert list(node_3th.input_nodes) == [node_2th]
        assert len(list(node_3th.output_nodes)) == 1

        # 4th node : permute in torch.Tensor, 2 outputs
        node_4th = next(node_3th.output_nodes)
        assert node_4th.node == torch.Tensor.permute
        assert list(node_4th.input_nodes) == [node_3th]
        assert len(list(node_4th.output_nodes)) == 2

        # 5th node : conv2d
        node_5th = next(node_4th.output_nodes)
        assert type(node_5th.node) == nn.Conv2d
        assert list(node_5th.input_nodes) == [node_4th]
        assert len(list(node_5th.output_nodes)) == 1

        # 6.7.8th node
        node_8th = next(next(next(node_5th.output_nodes).output_nodes).output_nodes)

        # 9th node : add, 2 inputs
        node_9th = next(node_8th.output_nodes)
        node_9th_from4th = list(node_4th.output_nodes)[1]
        assert node_9th_from4th == node_9th
        assert node_9th.node == torch.Tensor.__add__
        assert list(node_9th,input_nodes) == [node_8th, node_4th]
        assert len(list(node_9th.output_nodes)) == 1

        # 10th node : AdaptiveAvgPool2d
        node_10th = next(node_9th.output_nodes)
        assert type(node_10th.node) == nn.AdaptiveAvgPool2d
        assert list(node_10th.input_nodes) == [node_9th]
        assert len(list(node_10th.output_nodes)) == 1

        # 11th node : flatten of torch
        node_11th = next(node_10th.output_nodes)
        assert node_11th.node == torch.flatten
        assert list(node_11th.input_nodes) == [node_10th]
        assert len(list(node_11th.output_nodes)) == 1

        # more...

    def test_search_by_class_given_relu_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_class(nn.ReLU))) == 3

    def test_search_by_class_given_conv2d_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_class(nn.Conv2d))) == 2

    def test_search_by_class_given_linear_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_class(nn.Linear))) == 4

    def test_search_by_class_given_pool2d_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_class(nn.AdaptiveAvgPool2d))) == 1

    def test_search_by_op_type_given_relu_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_op_type("ReLU"))) == 3

    def test_search_by_op_type_given_conv2d_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_op_type("Conv2d"))) == 2

    def test_search_by_op_type_given_linear_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_op_type("Linear"))) == 4

    def test_search_by_op_type_given_pool2d_when_any_pass(self, dag):
        assert len(list(dag.search_nodes_by_op_type("AdaptiveAvgPool2d"))) == 1

    def test_search_by_name_type_given_embedding_0_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("embedding.0").node) == nn.Embedding

    def test_search_by_name_type_given_embedding_2_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("embedding.1").node) == nn.Linear

    def test_search_by_name_type_given_embedding_3_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("embedding.2").node) == nn.ReLU

    def test_search_by_name_type_given_classifier_0_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("classifier.0").node) == nn.Linear

    def test_search_by_name_type_given_classifier_1_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("classifier.1").node) == nn.Linear

    def test_search_by_name_type_given_feature_0_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("feature.0").node) == nn.Conv2d

    def test_search_by_name_type_given_feature_0_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("feature.1").node) == nn.ReLU

    def test_search_by_name_type_given_pool_when_any_pass(self, dag):
        assert type(dag.search_nodes_by_name("pool").node) == nn.AdaptiveAvgPool2d

    def test_search_by_name_prefix_given_embedding_when_any_pass(self, dag):
        gen_embedding = dag.get_nodes_by_name_prefix("emdedding.")
        assert type(next(gen_embedding).node) == nn.Embedding
        assert type(next(gen_embedding).node) == nn.Linear
        assert type(next(gen_embedding).node) == nn.ReLU

    def test_search_by_name_prefix_given_feature_when_any_pass(self, dag):
        gen_feature = dag.get_nodes_by_name_prefix("feature.")
        assert type(next(gen_feature).node) == nn.Conv2d
        assert type(next(gen_feature).node) == nn.ReLU


class TestNetworkModify():
    def test_replace_node_given_leakyrelu_when_embedding_2_pass(self, dag, inputs_of_model):
        model = dag.network
        relu_node = dag.get_node_by_name("emdedding.2")
        new_leaky_relu_node = torch.nn.LeakyReLU(0.1)
        dag.replace_node(relu_node, new_leaky_relu_node)
        output = model(inputs_of_model)

        assert relu_node.node == new_leaky_relu_node
        assert torch.nn.LeakyReLU in [type(module) for _, module in model.named_modules()]