# 论文第三章的层级渐进式多样本槽复用

本目录独立于上游源码。当前两个推理入口使用官方 FHEON 提交
`289c4dfcbccd310ed56de0fc3a5ce0baf85e1ade` 的 ResNet20、VGG11
权重和 OpenFHE CKKS 接口。密文卷积等内核复用了此前的 FHEON 实验实现，
本目录将其接入按实际批长执行的调度器，并使 ResNet20 的四样本分类头保持打包。
两个入口均读取 CIFAR-10 二进制测试集；图像编号从 0 开始。

## 构建和测试

在当前服务器执行以下命令。OpenFHE 的路径指向已有的 1.6.1 安装。
构建产物、日志及本轮实验输出均可放在 auto 内。

~~~sh
cd /home/cy/cy/cycodetwo/autofheon/auto
base=/home/cy/cy/cycodetwo/fheon-20261203
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENFHE_PREFIX="$base/build-validation/deps/openfhe-1.6.1"
cmake --build build -j2
python3 test_schedule.py
OMP_NUM_THREADS=2 ./build/check_ckks all
~~~

## 从标定到执行

以下以 ResNet20 为例。每条候选路线每次单独启动一个进程，读取权重和数据、做离线准备、加密、完成前向推理、解密并写回分类分数。标定记录该进程的完整墙钟时间和操作系统峰值 RSS。多次有效标定取时间均值、RSS 最大值。工作进程使用私有临时编码目录，成功后释放其占用的磁盘空间。因标定包含准备和 I/O，使用这些数值时应注明计时范围。

~~~sh
cd /home/cy/cy/cycodetwo/autofheon/auto
base=/home/cy/cy/cycodetwo/fheon-20261203
keys="$base/experiments/resnet20/runs/four-U9u8XTsj/shared-keys"
data="$base/datasets/cifar-10-batches-bin/test_batch.bin"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4
python3 schedule.py routes resnet20
python3 schedule.py calibrate resnet20 --bits 0 1 2 3 --repeat 1 --keys "$keys" --cifar "$data" --profile calibration-resnet
python3 schedule.py plan resnet20 --images 7 --memory-kib 16777216 --reserve-kib 1048576 --profile calibration-resnet
python3 schedule.py run resnet20 --first 0 --images 7 --memory-kib 16777216 --reserve-kib 1048576 --keys "$keys" --cifar "$data" --profile calibration-resnet --output inference-resnet
~~~

上例的内存预算为 16 GiB，余量为 1 GiB。调度使用峰值估计筛选路线；参数本身不设置操作系统内存硬限额。应在与执行相同的机器、模型、权重、CKKS 参数、线程数和版本上重新标定，并为不同配置使用不同的 profile 目录。
每次成功标定保存 measurement.json、output/logits.csv、output/ops.csv、worker.log 和 rss.kib。执行输出沿用相同的批次目录结构，logits.csv 保存原始图片编号、预测类别和十个分类分数。

若切换到 VGG11，将模型名换成 vgg11、标定和结果目录换成独立目录，并使用
`$base/experiments/vgg11/runs/sixteen-96crBFq2/shared-keys` 中的对应密钥。
路线整数从低位到高位表示各下采样点是否合并。ResNet20 为 0–3；VGG11 为 0–15。
两个入口使用 16,384 槽、环维数 32,768 的相应性能实验上下文。沿用已有的扩展旋转密钥时，推理只读取密钥目录。使用未扩展过的官方分层密钥时，先将它们复制到本次实验的私有目录，再调用相应可执行文件的 extend 模式。该模式会在传入的密钥目录中补充旋转密钥：

~~~sh
# PRIVATE_KEYS 是本次新复制的密钥目录；NEW_OUT 必须尚未存在
./build/resnet20_auto .. "$data" "$PRIVATE_KEYS" "$NEW_OUT" extend 0
~~~

## 算法对应关系

| 论文位置 | 实现和核对方式 |
|---|---|
| 3.1 容量与代价调度 | schedule.py 从网络阶段峰值、合并点输出和后续暂存需求枚举可行路线。estimate 计算各阶段密文数乘阶段耗时、压缩输入数乘单输入耗时及合并组数乘单组合并耗时。plan 根据有效实测路线做精确覆盖动态规划，以预计总时间最小为目标，串行峰值取各批最大值。 |
| 3.2 压缩与树状合并 | merge.inc 逐样本用明文掩码提取有效槽，按新旧槽距差左移，再将各密文组右移至目标区间，成对求和。内核支持多输入汇聚，两个现有模型的候选合并点使用二路树。 |
| 3.3 明文周期复制 | plain_bank.h 按当前样本数、槽距和 CKKS 层级准备权重、偏置、激活缩放与掩码。区间外填零。卷积权重按输出通道离线编码、在线分批读入。 |
| 3.4 联合推理 | resnet_runner.h、vgg_experiment.cpp 和 packed_head.inc 提供空间旋转卷积、边界清洗、切比雪夫 ReLU、FHEON 自举、步长卷积、平均池化、GAP 和 FC。最后一个密文只解密一次，从各样本槽区间提取分类分数。 |

例如 ResNet20 路线 3 在 layer2_block1 和 layer3_block1 之后分别使用 8,192 和 4,096 的槽距。VGG11 路线 15 第四阶段使用 1,024 的槽距，给后续 FC 的 1,024 个输出留足空间，16 个样本正好占满 16,384 槽。

分项估算可用 `python3 schedule.py estimate resnet20 --bits 3 --components costs.json`。
其中 stage_seconds 是三个阶段各处理一个密文的秒数，merge_costs 是两个合并点各自的
[单输入压缩秒数, 单组合并秒数]。首次合并的隔离成本归入合并项。分项估算用于分析路线开销；批间 DP 使用完整推理实测标定。

check_ckks.cpp 使用独立生成的 CKKS 测试密钥。布局测试给无效槽填入干扰值并核对整条解密向量。参数和算子测试将多个样本的联合计算结果分别与明文参考值比较；切比雪夫 ReLU 的误差包含多项式本身对理想 ReLU 的近似误差。自举测试使用小型测试上下文，检查有效层数是否恢复以及各槽数值是否保持。

