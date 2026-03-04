import torch

def test_cuda():
    print('PyTorch version:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('CUDA device count:', torch.cuda.device_count())
        print('Current CUDA device:', torch.cuda.current_device())
        print('CUDA device name:', torch.cuda.get_device_name(1))
        # 测试张量运算在第二块显卡
        device = torch.device('cuda:1')
        x = torch.rand(3, 3).to(device)
        y = torch.rand(3, 3).to(device)
        z = x + y
        print('Tensor computation successful on cuda:1, result:', z)
    else:
        print('CUDA is not available!')

if __name__ == '__main__':
    test_cuda()
