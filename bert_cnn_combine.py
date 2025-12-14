# from gensim.models import word2vec
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from transformers import BertModel, BertPreTrainedModel, BertConfig, RobertaConfig, RobertaModel, AlbertConfig
# from Umami.classification.umami_my.model.bert_encoder import CharBertEncoder
import torch.nn.functional as F
# from torchsummary import summary
# from torchviz import make_dot


class BertCNNModel_Combine(nn.Module):
    def  __init__(self):
        super(BertCNNModel_Combine, self).__init__()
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
            nn.Linear(in_features=self.filter_size * len(self.window_sizes)+64,out_features=1),
            # nn.ReLU(),
            # nn.Linear(in_features=128,out_features=self.num_labels)
            )
        self.combine = CombinedModel() 

    def forward(self, inputs,features, token_type_ids=None, attention_mask=None, position_ids=None):
        # print(features.shape)
        outputs = self.bert(inputs, attention_mask=attention_mask)
        features = features.squeeze()
        if features.dim() == 1:
            features = features.unsqueeze(0)
        input1, input2 = torch.split(features, [420, 248], dim=1)
        embed_x = outputs[0]
        embed_x = self.dropout(embed_x)

        embed_x = embed_x.permute(0, 2, 1)
        out = [conv(embed_x) for conv in self.convs]
        out = torch.cat(out, dim=1)
        out = out.view(-1, out.size(1))     # 
        out1 = self.combine(input1,input2)  # 32,128
        # print(out1.shape)
        out_all = torch.cat((out, out1), dim=1)
        out_all = F.dropout(input=out_all, p=self.dropout_rate)
        out_all = self.fc(out_all).squeeze(1)
        out_all = out_all.sigmoid()

        return out_all

class CNN1(nn.Module):
    def __init__(self):
        super(CNN1, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.fc_layer = nn.Linear(64 * 105, 128)  # 假设输出维度为128

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x


# 定义第二个CNN分支
class CNN2(nn.Module):
    def __init__(self):
        super(CNN2, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.fc_layer = nn.Linear(64 * 62, 128)  # 假设输出维度为128

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x


# 定义DNN部分
class DNN(nn.Module):
    def __init__(self):
        super(DNN, self).__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.fc_layers(x)
        return x


# 整合两个CNN和DNN
class CombinedModel(nn.Module):
    def __init__(self):
        super(CombinedModel, self).__init__()
        self.cnn1 = CNN1()
        self.cnn2 = CNN2()
        self.dnn = DNN()

    def forward(self, input1, input2):
        out1 = self.cnn1(input1)
        out2 = self.cnn2(input2)
        combined = torch.cat((out1, out2), dim=1)
        output = self.dnn(combined)
        return output

