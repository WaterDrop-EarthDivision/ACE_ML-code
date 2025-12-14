# from gensim.models import word2vec
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from transformers import BertModel, BertPreTrainedModel, BertConfig, RobertaConfig, RobertaModel, AlbertConfig
# from Umami.classification.umami_my.model.bert_encoder import CharBertEncoder
import torch.nn.functional as F
# from torchsummary import summary
# from torchviz import make_dot


class BertCNNModel_DNN_Combine(nn.Module):
    def  __init__(self):
        super(BertCNNModel_DNN_Combine, self).__init__()
        self.num_labels = 1
        self.hidden_size = 768
        # self.sen_char_encoder = CharBertEncoder()
        model_config = BertConfig.from_pretrained("./process/iumami_model")
        self.window_sizes = [1,2,3]
        self.max_text_len = 32  #self.num_labels + 2
        self.bert = BertModel(model_config)
        self.dropout = nn.Dropout(0.1)
        self.dropout_rate = 0.1
        self.filter_size = 250
        self.dense_1 = nn.Linear(self.hidden_size, 1)
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(in_channels=self.hidden_size,
                                    out_channels=self.filter_size,
                                    kernel_size=h),
                          nn.ReLU(),
                          nn.MaxPool1d(kernel_size=self.max_text_len - h + 1))
            for h in self.window_sizes
        ])
        self.fc = nn.Sequential(
            nn.Linear(in_features=self.filter_size * len(self.window_sizes)+256,out_features=256),
            nn.ReLU(),
            # nn.Linear(in_features=512,out_features=128),
            # nn.ReLU(),
            nn.Linear(in_features=256,out_features=self.num_labels),
            )
        self.combine = CombinedModel() 

    def forward(self, inputs,features, token_type_ids=None, attention_mask=None, position_ids=None):
        # print(features.shape)
        outputs = self.bert(inputs, attention_mask=attention_mask)
        features = features.squeeze()
        # input1, input2 = torch.split(features, [420, 248], dim=1)
        embed_x = outputs[0]
        embed_x = self.dropout(embed_x)

        embed_x = embed_x.permute(0, 2, 1)
        out = [conv(embed_x) for conv in self.convs]
        out = torch.cat(out, dim=1)
        out = out.view(-1, out.size(1))     # 
        # print(out.shape)
        out1 = self.combine(features)  # 32,128
        if out1.dim() == 1:
            out1 = out1.unsqueeze(0)  # 如果out1是一维的，就在第0个位置添加一个维度
        # print(out1.shape)
        # print(out1.shape)
        out_all = torch.cat((out, out1), dim=1)
        out_all = F.dropout(input=out_all, p=self.dropout_rate)
        out_all = self.fc(out_all).squeeze(1)
        out_all = out_all.sigmoid()

        return out_all


# class CombinedModel(nn.Module):
#     def __init__(self ,input_dim=668, hidden_dims=[512, 256, 128], output_dim=256):
#         super(CombinedModel, self).__init__()
#         layers = []

#         # 添加输入层到第一个隐藏层的线性层和激活函数
#         layers.append(nn.Linear(input_dim, hidden_dims[0]))
#         layers.append(nn.ReLU())

#         # 添加隐藏层
#         for i in range(1, len(hidden_dims)):
#             layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
#             layers.append(nn.ReLU())

#         # 添加输出层
#         layers.append(nn.Linear(hidden_dims[-1], output_dim))

#         # 将所有层封装到Sequential容器中
#         self.model = nn.Sequential(*layers)

#     def forward(self, x):
#         return self.model(x)

class CombinedModel(nn.Module):
    def __init__(self ,input_dim=668, hidden_dims=[512, 384, 256], output_dim=256):
        super(CombinedModel, self).__init__()
        layers = []

        # 添加输入层到第一个隐藏层的线性层和激活函数
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.ReLU())

        # 添加隐藏层
        for i in range(1, len(hidden_dims)):
            layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            layers.append(nn.ReLU())

        # 添加输出层
        layers.append(nn.Linear(hidden_dims[-1], output_dim))

        # 将所有层封装到Sequential容器中
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
