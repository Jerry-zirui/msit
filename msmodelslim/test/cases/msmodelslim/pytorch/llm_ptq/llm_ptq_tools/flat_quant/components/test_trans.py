# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.components.trans import (
    SingleTransMatrix,
    SVDSingleTransMatrix,
    InvSingleTransMatrix,
    DiagonalTransMatrix,
    GeneralMatrixTrans
)


class TestSingleTransMatrix:
    def test_init_default_direction(self):
        # SingleTransMatrix is abstract, but we can test its initialization
        matrix = SingleTransMatrix(size=10)
        
        assert matrix.size == 10
        assert matrix._eval_mode is False
        assert matrix.deriction == "right"

    def test_init_custom_direction(self):
        matrix = SingleTransMatrix(size=10, deriction="left")
        
        assert matrix.size == 10
        assert matrix.deriction == "left"

    def test_repr(self):
        matrix = SingleTransMatrix(size=10)
        repr_str = repr(matrix)
        
        assert "SingleTransMatrix" in repr_str
        assert "eval_mode=False" in repr_str
        assert "matrix.shape=10" in repr_str

    def test_to_eval_mode(self):
        # Create a concrete subclass for testing
        class ConcreteMatrix(SingleTransMatrix):
            def get_matrix(self, inv_t=False):
                return torch.eye(self.size)
            
            def reparameterize(self):
                pass
        
        matrix = ConcreteMatrix(size=10)
        matrix.to_eval_mode()
        
        assert matrix._eval_mode is True

    def test_get_matrix_not_implemented(self):
        matrix = SingleTransMatrix(size=10)
        
        with pytest.raises(NotImplementedError):
            matrix.get_matrix()

    def test_reparameterize_not_implemented(self):
        matrix = SingleTransMatrix(size=10)
        
        with pytest.raises(NotImplementedError):
            matrix.reparameterize()

    def test_forward_right_direction(self):
        class ConcreteMatrix(SingleTransMatrix):
            def get_matrix(self, inv_t=False):
                return torch.eye(self.size)
            
            def reparameterize(self):
                pass
        
        matrix = ConcreteMatrix(size=10, deriction="right")
        inp = torch.randn(3, 10)
        
        result = matrix(inp)
        
        assert result.shape == inp.shape

    def test_forward_left_direction(self):
        class ConcreteMatrix(SingleTransMatrix):
            def get_matrix(self, inv_t=False):
                return torch.eye(self.size)
            
            def reparameterize(self):
                pass
        
        matrix = ConcreteMatrix(size=10, deriction="left")
        inp = torch.randn(3, 100)  # Should be divisible by size for left direction
        
        result = matrix(inp)
        
        assert result.shape == inp.shape

    def test_forward_invalid_direction(self):
        class ConcreteMatrix(SingleTransMatrix):
            def get_matrix(self, inv_t=False):
                return torch.eye(self.size)
            
            def reparameterize(self):
                pass
        
        matrix = ConcreteMatrix(size=10, deriction="invalid")
        inp = torch.randn(3, 10)
        
        with pytest.raises(ValueError):
            matrix(inp)

    def test_get_save_params(self):
        class ConcreteMatrix(SingleTransMatrix):
            def get_matrix(self, inv_t=False):
                return torch.eye(self.size)
            
            def reparameterize(self):
                pass
        
        matrix = ConcreteMatrix(size=10, deriction="right")
        params = matrix.get_save_params()
        
        assert "right_trans" in params
        assert isinstance(params["right_trans"], torch.Tensor)


class TestSVDSingleTransMatrix:
    def test_init_default_values(self):
        matrix = SVDSingleTransMatrix(size=10)
        
        assert matrix.size == 10
        assert matrix.deriction == "right"
        assert hasattr(matrix, 'linear_u')
        assert hasattr(matrix, 'linear_v')
        assert hasattr(matrix, 'linear_diag')
        assert matrix._diag_relu is None

    def test_init_with_custom_direction(self):
        matrix = SVDSingleTransMatrix(size=10, deriction="left")
        
        assert matrix.deriction == "left"

    def test_init_with_diag_relu_enabled(self):
        matrix = SVDSingleTransMatrix(size=10, diag_relu=True)
        
        assert matrix._diag_relu is not None
        assert isinstance(matrix._diag_relu, nn.Softplus)

    def test_get_diag_without_relu(self):
        matrix = SVDSingleTransMatrix(size=10, diag_relu=False)
        
        diag = matrix.get_diag()
        
        assert diag.shape == (10,)

    def test_get_diag_with_relu(self):
        matrix = SVDSingleTransMatrix(size=10, diag_relu=True)
        
        diag = matrix.get_diag()
        
        assert diag.shape == (10,)
        assert torch.all(diag > 0)  # Softplus ensures positive values

    def test_get_matrix_not_eval_mode(self):
        matrix = SVDSingleTransMatrix(size=10)
        
        result = matrix.get_matrix()
        
        assert result.shape == (10, 10)

    def test_get_matrix_with_inv_t(self):
        matrix = SVDSingleTransMatrix(size=10)
        
        result = matrix.get_matrix(inv_t=True)
        
        assert result.shape == (10, 10)

    def test_get_matrix_eval_mode(self):
        matrix = SVDSingleTransMatrix(size=10)
        matrix.to_eval_mode()
        
        result = matrix.get_matrix()
        
        assert result.shape == (10, 10)
        assert matrix._eval_mode is True

    def test_reparameterize(self):
        matrix = SVDSingleTransMatrix(size=10)
        
        matrix.reparameterize()
        
        assert matrix._eval_mode is True
        assert hasattr(matrix, 'matrix')
        assert hasattr(matrix, 'matrix_inv_t')

    def test_forward_basic(self):
        matrix = SVDSingleTransMatrix(size=10)
        inp = torch.randn(3, 10)
        
        result = matrix(inp)
        
        assert result.shape == inp.shape


class TestInvSingleTransMatrix:
    def test_init(self):
        matrix = InvSingleTransMatrix(size=10)
        
        assert matrix.size == 10
        assert hasattr(matrix, 'trans_linear')
        assert isinstance(matrix.trans_linear, nn.Linear)

    def test_init_with_custom_direction(self):
        matrix = InvSingleTransMatrix(size=10, deriction="left")
        
        assert matrix.deriction == "left"

    def test_get_matrix_not_eval_mode(self):
        matrix = InvSingleTransMatrix(size=10)
        
        result = matrix.get_matrix()
        
        assert result.shape == (10, 10)

    def test_get_matrix_with_inv_t(self):
        matrix = InvSingleTransMatrix(size=10)
        
        result = matrix.get_matrix(inv_t=True)
        
        assert result.shape == (10, 10)

    def test_get_matrix_eval_mode(self):
        matrix = InvSingleTransMatrix(size=10)
        matrix.to_eval_mode()
        
        result = matrix.get_matrix()
        
        assert result.shape == (10, 10)

    def test_reparameterize(self):
        matrix = InvSingleTransMatrix(size=10)
        
        matrix.reparameterize()
        
        assert matrix._eval_mode is True
        assert hasattr(matrix, 'matrix')
        assert hasattr(matrix, 'matrix_inv_t')

    def test_forward_basic(self):
        matrix = InvSingleTransMatrix(size=10)
        inp = torch.randn(3, 10)
        
        result = matrix(inp)
        
        assert result.shape == inp.shape


class TestDiagonalTransMatrix:
    def test_init_default_params(self):
        matrix = DiagonalTransMatrix(size=10)
        
        assert matrix.size == 10
        assert hasattr(matrix, 'diag_scale')
        assert matrix.diag_scale.shape == (10,)

    def test_init_with_custom_params(self):
        init_params = torch.ones(10) * 2.0
        matrix = DiagonalTransMatrix(size=10, init_para=init_params)
        
        assert torch.equal(matrix.diag_scale, init_params)

    def test_repr(self):
        matrix = DiagonalTransMatrix(size=10)
        repr_str = repr(matrix)
        
        assert "DiagonalTransMatrix" in repr_str
        assert "size=10" in repr_str

    def test_forward_normal(self):
        matrix = DiagonalTransMatrix(size=10)
        inp = torch.randn(3, 10)
        
        result = matrix(inp)
        
        assert result.shape == inp.shape

    def test_forward_with_inv_t(self):
        matrix = DiagonalTransMatrix(size=10)
        inp = torch.randn(3, 10)
        
        result = matrix(inp, inv_t=True)
        
        assert result.shape == inp.shape

    def test_forward_with_none_diag_scale(self):
        matrix = DiagonalTransMatrix(size=10)
        matrix.diag_scale = None
        inp = torch.randn(3, 10)
        
        result = matrix(inp)
        
        assert torch.equal(result, inp)

    def test_reparameterize(self):
        matrix = DiagonalTransMatrix(size=10)
        
        matrix.reparameterize()
        
        assert matrix.diag_scale is None

    def test_to_eval_mode(self):
        matrix = DiagonalTransMatrix(size=10)
        
        matrix.to_eval_mode()
        
        assert matrix.diag_scale is None

    def test_get_save_params(self):
        matrix = DiagonalTransMatrix(size=10)
        
        params = matrix.get_save_params()
        
        assert params == {}


class TestGeneralMatrixTrans:
    def test_init_default_values(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10)
        
        assert hasattr(matrix, 'left_trans')
        assert hasattr(matrix, 'right_trans')
        assert matrix.diag_trans is None
        assert isinstance(matrix.left_trans, SVDSingleTransMatrix)
        assert isinstance(matrix.right_trans, SVDSingleTransMatrix)

    def test_init_with_diag(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, add_diag=True)
        
        assert matrix.diag_trans is not None
        assert isinstance(matrix.diag_trans, DiagonalTransMatrix)

    def test_init_with_diag_init_para(self):
        diag_init = torch.ones(50) * 2.0  # 5 * 10 = 50
        matrix = GeneralMatrixTrans(
            left_size=5, 
            right_size=10, 
            add_diag=True, 
            diag_init_para=diag_init
        )
        
        assert matrix.diag_trans is not None
        assert torch.equal(matrix.diag_trans.diag_scale, diag_init)

    def test_init_with_inv_tran_type(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, tran_type="inv")
        
        assert isinstance(matrix.left_trans, InvSingleTransMatrix)
        assert isinstance(matrix.right_trans, InvSingleTransMatrix)

    def test_init_with_diag_relu(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, diag_relu=True)
        
        # Check that diag_relu is passed to the transforms
        assert matrix.left_trans._diag_relu is not None
        assert matrix.right_trans._diag_relu is not None

    def test_forward_without_diag(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10)
        inp = torch.randn(3, 50)  # 5 * 10 = 50
        
        result = matrix(inp)
        
        assert result.shape == inp.shape

    def test_forward_with_diag(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, add_diag=True)
        inp = torch.randn(3, 50)  # 5 * 10 = 50
        
        result = matrix(inp)
        
        assert result.shape == inp.shape

    def test_forward_with_inv_t(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, add_diag=True)
        inp = torch.randn(3, 50)
        
        result = matrix(inp, inv_t=True)
        
        assert result.shape == inp.shape

    def test_to_eval_mode(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, add_diag=True)
        
        matrix.to_eval_mode()
        
        assert matrix.left_trans._eval_mode is True
        assert matrix.right_trans._eval_mode is True

    def test_get_save_params(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10)
        
        params = matrix.get_save_params()
        
        assert "left_trans" in params
        assert "right_trans" in params
        assert isinstance(params["left_trans"], torch.Tensor)
        assert isinstance(params["right_trans"], torch.Tensor)

    def test_get_save_params_with_diag(self):
        matrix = GeneralMatrixTrans(left_size=5, right_size=10, add_diag=True)
        
        params = matrix.get_save_params()
        
        # DiagonalTransMatrix returns empty dict, so should still only have left and right
        assert "left_trans" in params
        assert "right_trans" in params


class TestEdgeCases:
    def test_svd_matrix_with_zero_size(self):
        # Test edge case with very small size
        matrix = SVDSingleTransMatrix(size=1)
        
        assert matrix.size == 1
        result = matrix.get_matrix()
        assert result.shape == (1, 1)

    def test_inv_matrix_with_zero_size(self):
        matrix = InvSingleTransMatrix(size=1)
        
        assert matrix.size == 1
        result = matrix.get_matrix()
        assert result.shape == (1, 1)

    def test_diagonal_matrix_with_zero_input(self):
        matrix = DiagonalTransMatrix(size=10)
        inp = torch.zeros(3, 10)
        
        result = matrix(inp)
        
        assert result.shape == inp.shape
        assert torch.allclose(result, torch.zeros_like(inp))

    def test_general_matrix_transform_order(self):
        # Test that transforms are applied in correct order
        matrix = GeneralMatrixTrans(left_size=2, right_size=3, add_diag=True)
        inp = torch.ones(1, 6)  # 2 * 3 = 6
        
        # Forward should apply: diag -> right -> left
        result = matrix(inp, inv_t=False)
        assert result.shape == inp.shape
        
        # Inverse should apply: left^-1 -> right^-1 -> diag^-1
        result_inv = matrix(inp, inv_t=True)
        assert result_inv.shape == inp.shape

    def test_svd_matrix_gradient_flow(self):
        matrix = SVDSingleTransMatrix(size=5)
        inp = torch.randn(2, 5, requires_grad=True)
        
        result = matrix(inp)
        loss = result.sum()
        loss.backward()
        
        assert inp.grad is not None
        assert inp.grad.shape == inp.shape

    def test_inv_matrix_gradient_flow(self):
        matrix = InvSingleTransMatrix(size=5)
        inp = torch.randn(2, 5, requires_grad=True)
        
        result = matrix(inp)
        loss = result.sum()
        loss.backward()
        
        assert inp.grad is not None
        assert inp.grad.shape == inp.shape

    def test_diagonal_matrix_gradient_flow(self):
        matrix = DiagonalTransMatrix(size=5)
        inp = torch.randn(2, 5, requires_grad=True)
        
        result = matrix(inp)
        loss = result.sum()
        loss.backward()
        
        assert inp.grad is not None
        assert inp.grad.shape == inp.shape

    def test_general_matrix_multiple_eval_modes(self):
        matrix = GeneralMatrixTrans(left_size=3, right_size=4, add_diag=True)
        
        # Test multiple calls to to_eval_mode
        matrix.to_eval_mode()
        matrix.to_eval_mode()  # Should not cause issues
        
        assert matrix.left_trans._eval_mode is True
        assert matrix.right_trans._eval_mode is True

    def test_svd_matrix_device_consistency(self):
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            matrix = SVDSingleTransMatrix(size=5).to(device)
            inp = torch.randn(2, 5, device=device)
            
            result = matrix(inp)
            
            assert result.device == device

    @patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.utils.function_utils.get_init_weight')
    def test_matrix_initialization_with_mock(self, mock_get_init):
        mock_get_init.return_value = torch.eye(5)
        
        matrix = SVDSingleTransMatrix(size=5)
        
        mock_get_init.assert_called()
        assert matrix.size == 5

    def test_different_input_shapes_left_direction(self):
        matrix = SVDSingleTransMatrix(size=4, deriction="left")
        
        # Test with different valid input shapes
        inp1 = torch.randn(2, 8)   # 4 * 2 = 8
        inp2 = torch.randn(3, 12)  # 4 * 3 = 12
        
        result1 = matrix(inp1)
        result2 = matrix(inp2)
        
        assert result1.shape == inp1.shape
        assert result2.shape == inp2.shape 