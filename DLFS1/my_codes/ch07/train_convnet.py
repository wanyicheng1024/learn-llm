# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet
from common.trainer import Trainer
from common.util import im2col, col2im


def test_pooling():
    x = [
        [
            [[1,2,3,0],[0,1,2,4],[1,0,4,2],[3,2,0,1]],
            [[3,0,6,5],[4,2,4,3],[3,0,1,0],[2,3,3,1]],
            [[4,2,1,2],[0,1,0,4],[3,0,6,2],[4,2,4,5]]
        ]
    ]
    x = np.array(x)
    print(f"x.strides: {x.strides}")
    print(x.shape)
    col = im2col(x, 2, 2, 2, 0)
    print(col.shape)
    print(col)
    col = col.reshape(-1, 2*2)
    print(col.shape)
    print(col)
    # 最大值(2)
    out = np.max(col, axis=1)
    print(out.shape)
    print(out)
    # 转换(3) 大家务必要注意这里 书中给出pooling处理过程的图例并不完全对应实际代码的转换情况
    # 大家可以通过我写的和书中一样的示例数据 对比每次变换后的数组结构 发现最后是如何通过维度交换得到正确的答案的
    out = out.reshape(1, 2, 2, 3)
    print(out)
    out = out.transpose(0, 3, 1, 2) # 这个很关键
    print(out.shape)
    print(out)

# test_pooling()


# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)


# 处理花费时间较长的情况下减少数据 
x_train, t_train = x_train[:5000], t_train[:5000]
x_test, t_test = x_test[:1000], t_test[:1000]

print(f"x_train shape: {x_train.shape}")
print(f"t_train shape: {t_train.shape}")
print(f"x_test shape: {x_test.shape}")
print(f"t_test shape: {t_test.shape}")

#max_epochs = 20
max_epochs = 3

network = SimpleConvNet(input_dim=(1,28,28), 
                        conv_param = {'filter_num': 30, 'filter_size': 5, 'pad': 0, 'stride': 1},
                        hidden_size=100, output_size=10, weight_init_std=0.01)
                        
trainer = Trainer(network, x_train, t_train, x_test, t_test,
                  epochs=max_epochs, mini_batch_size=100,
                  optimizer='Adam', optimizer_param={'lr': 0.001},
                  evaluate_sample_num_per_epoch=1000)
trainer.train()

# 保存参数
network.save_params("params.pkl")
print("Saved Network Parameters!")


def work():
    # 绘制图形
    markers = {'train': 'o', 'test': 's'}
    x = np.arange(max_epochs)
    plt.plot(x, trainer.train_acc_list, marker='o', label='train', markevery=2)
    plt.plot(x, trainer.test_acc_list, marker='s', label='test', markevery=2)
    plt.xlabel("epochs")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.0)
    plt.legend(loc='lower right')
    plt.show()

if __name__ == '__main__':
    work()
