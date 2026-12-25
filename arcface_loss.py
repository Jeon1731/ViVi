import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(self, in_features, out_features, s=64.0, m=0.05):
        super(ArcFaceLoss, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m

        # 가중치 행렬 초기화
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.easy_margin = False # theta + m이 π(180°)를 넘어가면서 코사인 함수의 단조감소 특성으로 인해 생기는 학습 불안정성을 방지
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)

        # theta가 [0°,180°] 범위에 있을 때 함수 cos(theta + m)이 단조감소(변수가 커질수록 값이 작아지거나 일정하게 유지)하도록 함
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, input, label):
        # Feature와 Weight를 L2 정규화 (Normalization)
        # cos(theta)
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        # cos(theta + m)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2).clamp(0, 1))
        # cos(theta + m) = cos(theta)cos(m) - sin(theta)sin(m) 계산
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else: # 각도가 예각을 넘어설 때를 위한 예외 처리
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # 정답(label) 위치에만 마진(m) 적용
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s # 스케일링 (Scale factor s)

        # CrossEntropyLoss 계산
        # loss = F.cross_entropy(output, label)
        # return loss

        return output


class MultiTaskLoss(nn.Module):
    def __init__(self, embedding_dim=128, num_identity_classes=150,
                 classification_label_offset=150, classification_weight=1.0,
                 embedding_weight=1.0):
        super(MultiTaskLoss, self).__init__()
        self.arcface = ArcFaceLoss(embedding_dim, num_identity_classes)
        self.classification_label_offset = classification_label_offset
        self.classification_weight = classification_weight
        self.embedding_weight = embedding_weight

    def forward(self, classification_logits, embedding, labels):
        identity_labels, classification_labels = labels.unbind(dim=1)
        classification_targets = classification_labels - self.classification_label_offset

        classification_loss = F.cross_entropy(classification_logits, classification_targets)
        embedding_logits = self.arcface(embedding, identity_labels)
        embedding_loss = F.cross_entropy(embedding_logits, identity_labels)
        total_loss = (
            self.classification_weight * classification_loss
            + self.embedding_weight * embedding_loss
        )

        return total_loss, {
            "classification": classification_loss,
            "embedding": embedding_loss,
        }

        