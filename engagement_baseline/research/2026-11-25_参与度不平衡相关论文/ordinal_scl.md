|     | Supervised |     |       |            | Contrastive |            |               | Learning    |          |           | for | Ordinal |     |     |     |
| --- | ---------- | --- | ----- | ---------- | ----------- | ---------- | ------------- | ----------- | -------- | --------- | --- | ------- | --- | --- | --- |
|     |            |     |       | Engagement |             |            |               | Measurement |          |           |     |         |     |     |     |
|     |            |     |       |            | Sadaf       | Safa1,2,   | Ali Abedi1,2, | Shehroz     | S.       | Khan1,2,3 |     |         |     |     |     |
|     |            |     | 1KITE | Research   |             | Institute, | University    | Health      | Network, | Toronto,  |     | Canada  |     |     |     |
2Institute
|     |     |     |     | of  | Biomedical | Engineering, |     | University | of Toronto, |     | Toronto, | Canada |     |     |     |
| --- | --- | --- | --- | --- | ---------- | ------------ | --- | ---------- | ----------- | --- | -------- | ------ | --- | --- | --- |
3College of Engineering and Technology, American University of the Middle East, Kuwait
|     |     |     |     |     | {sadaf.safa, |     | ali.abedi, | shehroz.khan}@uhn.ca |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | ------------ | --- | ---------- | -------------------- | --- | --- | --- | --- | --- | --- | --- |
Abstract—Student engagement plays a crucial role in the suc- onanalyzingstudentvideosinvirtuallearningsessionstoinfer
cessfuldeliveryofeducationalprograms.Automatedengagement their engagement levels [6], [7].
measurement helps instructors monitor student participation, Various researchers have studied student engagement from
| identify       | disengagement, |          | and      | adapt        | their teaching |                  | strategies | to        |               |     |            |             |               |          |           |
| -------------- | -------------- | -------- | -------- | ------------ | -------------- | ---------------- | ---------- | --------- | ------------- | --- | ---------- | ----------- | ------------- | -------- | --------- |
|                |                |          |          |              |                |                  |            | different | perspectives. |     | Sinatra    | et al.      | [8] presented |          | a person- |
| enhance        | learning       | outcomes |          | effectively. | This           | paper identifies |            | two       |               |     |            |             |               |          |           |
|                |                |          |          |              |                |                  |            | oriented  | perspective   |     | on student | engagement, |               | defining | it as the |
| key challenges |                | in this  | problem: | class        | imbalance      | and              | incorpo-   |           |               |     |            |             |               |          |           |
rating order into engagement levels rather than treating it as combinationofastudent’saffective,behavioral,andcognitive
mere categories. Then, a novel approach to video-based student statesatthetimeoflearning.Theyarguedthatthesestatesare
engagement measurement in virtual learning environments is most effectively captured through fine-grained physiological
proposedthatutilizessupervisedcontrastivelearningforordinal
|                |     |                |      |         |           |              |            | and behavioral |     | measures, | such      | as facial |     | expressions, | facial  |
| -------------- | --- | -------------- | ---- | ------- | --------- | ------------ | ---------- | -------------- | --- | --------- | --------- | --------- | --- | ------------ | ------- |
| classification |     | of engagement. |      | Various | affective | and          | behavioral |                |     |           |           |           |     |              |         |
|                |     |                |      |         |           |              |            | action units,  | and | body      | postures. | Extending |     | this idea,   | D’Mello |
| features       | are | extracted      | from | video   | samples   | and utilized | to         | train          |     |           |           |           |     |              |         |
ordinalclassifierswithinasupervisedcontrastivelearningframe- et al. [9] suggested that student engagement is dynamic and
work (with a sequential classifier as the encoder). A key step not fixed over time. They propose that it should be assessed
involvestheapplicationofdiversetime-seriesdataaugmentation on a fine-grained timescale that ranges from seconds to a
| techniques        |     | to these | feature      | vectors, | enhancing  | model     | training. |              |                     |       |     |                   |          |            |          |
| ----------------- | --- | -------- | ------------ | -------- | ---------- | --------- | --------- | ------------ | ------------------- | ----- | --- | ----------------- | -------- | ---------- | -------- |
|                   |     |          |              |          |            |           |           | few minutes. | As                  | such, | the | task of measuring |          | engagement | is       |
| The effectiveness |     | of       | the proposed |          | method was | evaluated | using     | a            |                     |       |     |                   |          |            |          |
|                   |     |          |              |          |            |           |           | framed       | as a spatiotemporal |       |     | data analysis     | problem. | In         | order to |
publiclyavailabledatasetforengagementmeasurement,DAiSEE,
containingvideosofstudentswhoparticipatedinvirtuallearning gauge engagement levels from video data, it is crucial not
programs. The results demonstrate the robust ability of the only to assess the student’s state in each individual video
proposed method for the classification of the engagement level. framebutalsotoanalyzechangesinthestudent’sstatesacross
| This     | approach | promises  | a       | significant | contribution |            | to under- |               |        |            |         |            |         |                |     |
| -------- | -------- | --------- | ------- | ----------- | ------------ | ---------- | --------- | ------------- | ------ | ---------- | ------- | ---------- | ------- | -------------- | --- |
|          |          |           |         |             |              |            |           | consecutive   | frames | [6],       | [7],    | [10]–[12]. | Machine | learning       | and |
| standing | and      | enhancing | student | engagement  |              | in virtual | learning  |               |        |            |         |            |         |                |     |
|          |          |           |         |             |              |            |           | deep learning |        | techniques | applied | to         | videos  | for engagement |     |
environments.
Index Terms—Student Engagement, Supervised Contrastive measurement can be categorized into two main approaches:
Learning, Ordinal Classification, Imbalanced Classification. end-to-endmethods,inwhichrawvideodataaredirectlyana-
lyzedbydeeplearningalgorithms,andfeature-basedmethods,
I. INTRODUCTION wherehandcraftedfeaturesareinitiallyextractedfromtheraw
|     |     |     |     |     |     |     |     | video and | subsequently |     | analyzed | using | machine |     | learning / |
| --- | --- | --- | --- | --- | --- | --- | --- | --------- | ------------ | --- | -------- | ----- | ------- | --- | ---------- |
With the shift towards virtual learning in an increasingly deeplearningalgorithmstooutputtheengagementlevelofthe
digitalworld,examiningstudentengagementlevelsinthisnew personinthevideo[6],[7].Bothapproachesstrugglewithtwo
educationalsettingiscrucial[1],[2].Recentevidencesuggests main challenges: class confusion and imbalanced distribution
that students in virtual education exhibit lower engagement ofsamplesacrossengagementlevels.Thefirstchallengeisthe
than their in-person counterparts [3]. Understanding and eval- issueofclassconfusion[13],wherethere’ssignificantoverlap
uating student engagement in virtual learning environments orsimilaritybetweensamplesfromdistinctclassesorengage-
is essential due to its strong correlation with academic per- mentlevels,makingthemdifficulttodifferentiate.Thesecond
formance [4]. Moreover, teachers who are aware of student challengeistheimbalanceinthedistributionofsamplesacross
engagement levels can refine their instructional methods to different classes, with some levels of engagement containing
achieve better outcomes [5]. However, assessing engagement significantly more samples than others [6], [7], [10], [14].
in virtual settings is challenging, especially in large student Variousstrategieshavebeenproposedtodealwiththeafore-
groups [6]. Consequently, there is a clear need to develop mentioned challenges and to carry out video-based engage-
automated approaches to measure student participation [7]. ment measurements [6], [7]. Some of these include sophisti-
Such methods can help instructors intervene and address cated end-to-end deep learning architectures mostly equipped
engagement concerns more effectively to enhance learning. with attention mechanisms [15]–[17]. Other approaches in-
To tackle this challenge, various machine-learning and deep- clude extracting affective and behavioral features related to
learning algorithms have been developed, primarily focusing engagement from video data and analyzing them using se-

quential deep-learning models [12], [17]–[20], [20], [20]– Networks (CNNs), such as 3D CNNs [40]–[42], [44], or a
[27].TechniquessuchastheSyntheticMinorityOversampling combinationof2DCNNsandsequentialneuralnetworkssuch
Technique (SMOTE) [22], [28] and weighted loss functions asRecurrentNeuralNetworks(RNNs)[15],TemporalConvo-
[10] are also employed to address the issue of imbalanced lutional Networks (TCNs) [10], and transformers [16]. On the
distribution of samples across different classes. other hand, feature-based approaches have been designed to
Contrastive learning has emerged as a powerful tool for decouple feature extraction from sequential modeling. These
learning effective representations from various data modali- techniques extract features, either handcrafted behavioral and
ties, including visual data [29]–[31] as well as multivariate affective features [12], [17], [19], [21]–[27] or traditional
time series data [32], and solving classification [29]–[31] computer-vision features [18], [20], from consecutive video
and regression [33] problems in various applications. Con- frames, and subsequently analyze them using sequential mod-
trastive learning has demonstrated excellent results in both els such as RNNs [12], [21], [24]–[27] and TCNs [5], [12],
self-supervised [29] and supervised learning settings [30], [23] or non-sequential models such as bag-of-words [55]. A
[31], [33]. A deep neural network in a contrastive learning notable advancement in this domain is the use of Spatial-
setting usually comprises a convolutional subnetwork (called Temporal Graph Convolutional Networks (ST-GCNs) [54],
an encoder) followed by a fully-connected subnetwork (called which inherently analyze spatial-temporal facial landmarks
a projection head). This network is trained to learn effec- and learn these features without requiring raw facial videos.
tive representations from input data to differentiate between Such models reduce the dependency on raw video data by
samples in different classes [29]–[31]. Contrastive learning focusing on learned landmark representations. In contrast,
has shown to be effective in handling the aforementioned some feature-based methodologies bypass sequential analysis
challengesofclassconfusion[13],[34]andimbalanceddistri- by directly computing functionals of the extracted features
butionofsamplesacrossclasses[35],[35].Previousworkhas (e.g., mean, standard deviation), which are then fed into non-
also suggested the quantification and annotation of emotions sequential models such as support vector machines [18], [19],
(as combinations of valence and arousal [12], [36]) as ordinal [24]. While effective, these functional-based methods may
variables to represent a natural order between engagement suffer from information loss when determining the optimal
levels and not merely as distinct categories. We combine window size for functional calculation [12].
these ideas and formulate a supervised contrastive learning
Although existing techniques for engagement measurement
approach for ordinal classification of student engagement in
haveshownpromisingresults,theystillfacemajorchallenges,
online setting. It is expected that this approach should handle
such as class confusion and an imbalanced distribution of
the class imbalance and improve overall classification per-
samples across engagement classes [10], [15], [22]. Under-
formance between different engagement levels. Our primary
representation of certain engagement classes can lead the
contributions are as follows:
model to develop a bias towards overrepresented classes,
• Forthefirsttimeinthefieldofengagementmeasurement therebycompromisingpredictionaccuracyonminorityclasses
[6], [7], [37], supervised contrastive learning equipped
[10], [15], [22]. Some efforts have focused on overcoming
with augmentation techniques for time series / sequential
these issues, such as incorporating attention mechanisms in
data [32], [38] is used to handle class confusion and
deep neural networks to better distinguish between different
imbalanced distribution of samples across classes.
levels of participation and counter-class confusion [15]–[17]
• Supervised contrastive learning is implemented in an and applying oversampling techniques such as SMOTE for
ordinal classification setting [12], [39] to improve the
underrepresented classes [22], [28], along with weighted loss
classification results.
functions to manage data imbalance [10], [15], [42]. Table 1
The remainder of this paper is structured as follows: Sec- summarizesrelatedworkbyhighlightingkeyfeatures,models,
tion II provides a review of existing methods for video- and techniques used to address class confusion and data
based engagement measurement. In Section III, the proposed imbalance.
method is detailed, discussing the techniques and strategies
While contrastive learning techniques have demonstrated
employed. The experimental setup, dataset, descriptions, and
considerable promise in various applications [29]–[32], they
experimentalresultsarepresentedinSectionIV,whileSection
have yet to be applied in the realm of engagement measure-
V concludes the paper with future research directions.
ment [6], [7], [37]. These methodologies have the capability
II. RELATEDWORK
to address issues of class imbalance [30] and class confusion
Video analysis remains at the forefront of major research inherent in engagement measurement problems, offering a
advancements in measuring engagement in online learning potential enhancement in the efficacy of predictive models.
settings [7]. The methodologies employed to address this This paper introduces the first utilization of supervised con-
task, primarily deep learning-based, are broadly categorized trastive learning in the domain of engagement measurement.
into end-to-end and feature-based approaches. [7], [11], [12]. The focus is on developing sequential deep-learning models
Table I provides an overview of these methods. End-to-end in a supervised contrastive learning setting and subsequently
approaches typically leverage deep learning techniques to articulatingthemasanordinalclassificationproblemtofurther
inputrawvideoframestospatiotemporalConvolutionalNeural improve performance.

TABLEI
ANOVERVIEWOFFEATURES,MODELS,ANDSTRATEGIESUSEDTODEALWITHCLASSCONFUSIONANDCLASSIMBALANCEINTHERELATEDWORKS.
| Ref., | Year | Features |              |     |     |     | Model  |          |     | Class | Imbalance |     | Method |     |
| ----- | ---- | -------- | ------------ | --- | --- | --- | ------ | -------- | --- | ----- | --------- | --- | ------ | --- |
| [40], | 2016 | None     | (end-to-end) |     |     |     | 3D-CNN | and LRCN |     | None  |           |     |        |     |
| [41], | 2019 | None     | (end-to-end) |     |     |     | 3D CNN |          |     | None  |           |     |        |     |
[42], 2019 None (end-to-end) Inflated 3D-CNN Weighted Loss Function
[15], 2021 None (end-to-end) ResNet-50 with LSTM Attention Mechanism
[10], 2021 None (end-to-end) ResNet with TCN Weighted Loss Function
| [43], | 2022 | None | (end-to-end) |     |     |     | ShuffleNet |     |     | None |     |     |     |     |
| ----- | ---- | ---- | ------------ | --- | --- | --- | ---------- | --- | --- | ---- | --- | --- | --- | --- |
[16], 2022 None (end-to-end) Video Transformer Attention Mechanism
| [44], | 2022 | None | (end-to-end) |     |     |     | 3D DenseNet |     |     | Attention |     | Mechanism |     |     |
| ----- | ---- | ---- | ------------ | --- | --- | --- | ----------- | --- | --- | --------- | --- | --------- | --- | --- |
[45], 2022 None (end-to-end) EfficientNet and TCN Attention Mechanism
| [18], | 2014 | Box                         | and Gabor | filter |     |     | SVM           |         |     | None |     |     |     |     |
| ----- | ---- | --------------------------- | --------- | ------ | --- | --- | ------------- | ------- | --- | ---- | --- | --- | --- | --- |
| [19], | 2017 | FAU,OpticalFlow,andHeadPose |           |        |     |     | SVM           |         |     | None |     |     |     |     |
| [20], | 2018 | LBP-TOP                     |           |        |     |     | Fully-connect | Network |     | None |     |     |     |     |
[22], 2018 BodyPose,FacialEmbedding,Eye Logistic Regression SMOTE
Gaze, Speech
| [23], | 2018 | Gaze, | Head   | Pose, AU   |        |     | TCN |     |     | None |     |     |     |     |
| ----- | ---- | ----- | ------ | ---------- | ------ | --- | --- | --- | --- | ---- | --- | --- | --- | --- |
| [24], | 2019 | Gaze, | Blink, | Head Pose, | Embed- |     | RNN |     |     | None |     |     |     |     |
ding
| [25], | 2020 | Gaze,Headpose,BodyPose,C3D |     |     |     |     | LSTM, GRU |     |     | None |     |     |     |     |
| ----- | ---- | -------------------------- | --- | --- | --- | --- | --------- | --- | --- | ---- | --- | --- | --- | --- |
[26], 2021 Gaze, Head Pose, FAU, and C3D Neural Turing Machines None
| [27], | 2022 | Eye | Gaze, | Head Pose, | and FAU |     | LSTM |     |     | None |     |     |     |     |
| ----- | ---- | --- | ----- | ---------- | ------- | --- | ---- | --- | --- | ---- | --- | --- | --- | --- |
[12], 2021 Valence,Arousal,Blink,andHand Ordinal TCN and LSTM None
Pose
| [5], | 2022 | FAU, | Micro-Macro-Motion |     |     |     | TCN |     |     | None |     |     |     |     |
| ---- | ---- | ---- | ------------------ | --- | --- | --- | --- | --- | --- | ---- | --- | --- | --- | --- |
[11], 2023 Valence,Arousal,Blink,andHand TCN Autoencoder None
Pose
| [46], | 2023 | FAU, | Eye Gaze,    | and Head | Pose |     | TCN and       | LSTM       |          | None |     |     |     |     |
| ----- | ---- | ---- | ------------ | -------- | ---- | --- | ------------- | ---------- | -------- | ---- | --- | --- | --- | --- |
| [47], | 2023 | None | (end-to-end) |          |      |     | ConvNeXtLarge |            | + ensem- | None |     |     |     |     |
|       |      |      |              |          |      |     | ble GRU       | and Bi-GRU |          |      |     |     |     |     |
[48], 2024 Visual, Textual, Acoustic Haar-MGL (Multimodal None
Graph Learning)
| [49], | 2024 | None | (end-to-end) |     |     |     | SFRNet | (ResNet-18 | +   | None |     |     |     |     |
| ----- | ---- | ---- | ------------ | --- | --- | --- | ------ | ---------- | --- | ---- | --- | --- | --- | --- |
ModernTCN)
[50], 2024 Eye State, Head posture, Writing MSC-Trans (Multi-feature- None
|       |      | Status, | Mobile       | Phone Usage |     |     | fusion Network)   |     |        |      |     |     |     |     |
| ----- | ---- | ------- | ------------ | ----------- | --- | --- | ----------------- | --- | ------ | ---- | --- | --- | --- | --- |
| [51], | 2024 | None    | (end-to-end) |             |     |     | Hybrid            |     | models | None |     |     |     |     |
|       |      |         |              |             |     |     | (EfficientNetV2-L |     | +      |      |     |     |     |     |
LSTM/GRU/Bi-LSTM/Bi-
GRU)
[52], 2024 Facial landmarks, Head Pose, SVM, kNN, and Random None
|     |     | Gaze, | Hand | Pose, | Valence, |     | Forest |     |     |     |     |     |     |     |
| --- | --- | ----- | ---- | ----- | -------- | --- | ------ | --- | --- | --- | --- | --- | --- | --- |
Arousal
| [28], | 2024 | Facial | Features  |     |     |     | Begging     | Ensemble | Hybrid | SMOTE |     |     |     |     |
| ----- | ---- | ------ | --------- | --- | --- | --- | ----------- | -------- | ------ | ----- | --- | --- | --- | --- |
|       |      |        |           |     |     |     | (1D ResNet  | +1D      | CNN)   |       |     |     |     |     |
| [53], | 2024 | Facial | Regions   |     |     |     | Facial      |          | Masked | None  |     |     |     |     |
|       |      |        |           |     |     |     | Autoencoder | (FMAE)   |        |       |     |     |     |     |
| [54], | 2024 | Facial | landmarks |     |     |     | ST-GCN,     | Ordinal  | ST-GCN | None  |     |     |     |     |
Proposed Valence, Arousal, Blink, Hand Ordinal TCN and LSTM Supervised Contrastive Learning
Pose
III. METHOD behavioralfeaturesareextractedfromsuccessivevideoframes
|     |     |     |     |     |     |     | [12]. | This | approach | allows | constructing | a sequence |     | of feature |
| --- | --- | --- | --- | --- | --- | --- | ----- | ---- | -------- | ------ | ------------ | ---------- | --- | ---------- |
Theproposedmethodforengagementmeasurementutilizes vectors or a multi-variate time series for each input video
| a video     | sample as | input, capturing |          | a person | sitting | in front |              |        |                   |         |        |            |         |             |
| ----------- | --------- | ---------------- | -------- | -------- | ------- | -------- | ------------ | ------ | ----------------- | ------- | ------ | ---------- | ------- | ----------- |
|             |           |                  |          |          |         |          | sample.      | Affect | features          | include | values | of valence |         | and arousal |
| of a webcam | during    | a virtual        | learning | session. | The     | method   |              |        |                   |         |        |            |         |             |
|             |           |                  |          |          |         |          | (2 features) |        | and a 256-element |         | latent | affective  | feature | vector      |
outputs a discrete ordinal level representing the individual’s [12]. Twelve behavioral features include eye-closure facial
| engagement | in the | video. | . The | intermediates | steps | are as |     |     |     |     |     |     |     |     |
| ---------- | ------ | ------ | ----- | ------------- | ----- | ------ | --- | --- | --- | --- | --- | --- | --- | --- |
actionunitintensity(1feature)[56],[57],xandycomponents
follows:
|     |     |     |     |     |     |     | of eye | gaze | direction | (2 features), | x,  | y, and | z components | of  |
| --- | --- | --- | --- | --- | --- | --- | ------ | ---- | --------- | ------------- | --- | ------ | ------------ | --- |
a) Feature extraction: In accordance with the definition headlocation(3features),pitch,yaw,androllasheadpose(3
| of engagement | in  | learning | settings | [8], [9], | affective | and |     |     |     |     |     |     |     |     |
| ------------- | --- | -------- | -------- | --------- | --------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

|     |     |     | Fig.1. | Supervisedcontrastivelearningforabinaryclassificationproblem. |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | ------ | ------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
features),x,y,andzcomponentsofwristlocation(3features) same label as i. |P(i)| represents the cardinality of P(i). In
[57]. For the purpose of joint fusion, the latent affective this context, the term anchor is assigned to the index i, while
feature vector is fed to a trainable auxiliary fully-connected thepositivesamplesareusedtodenotesampleswithidentical
network to reduce its dimensionality to 32, which is further labels, and the negative samples refer to samples that possess
concatenated to valence and arousal as well as behavioral different labels. In the course of loss function minimization
features to construct the feature vector for the input frame. and representation learning, the numerator within the inner
Please refer to section IV-B for feature extraction details. summation is maximized, thereby enhancing the similarity
b) Supervised Contrastive Learning: As a built-in first (quantifiedviathedotproduct)amongrepresentationsofsam-
stepinsupervisedcontrastivelearning[31],dataaugmentation ples with the same labels, i.e., positive pairs. Conversely, the
techniques (more details in Section IV-B) are applied to the denominatorisminimizedtolessenthesimilaritybetweenthe
original data samples (in our case multivariate time series) representations of samples with differing labels, i.e., negative
[32], [38]. The union of the original and augmented data pairs. As a result, the encoder and projection head learn to
samples and their associated labels is used for model training represent samples (shown as z = proj(enc(x ))) such that
|                          |     |     |       |            |     |             |         |               |            | i           | i          |     |       |
| ------------------------ | --- | --- | ----- | ---------- | --- | ----------- | ------- | ------------- | ---------- | ----------- | ---------- | --- | ----- |
|                          |     |     |       |            |     |             | samples | with the same | labels are | represented | similarly, |     | while |
| {x,y},i∈I={1,2,...,N}, i | i   |     | which | is carried | out | through two |         |               |            |             |            |     |       |
distinct phases, detailed as follows. samples with different labels are represented differently (see
|     |                  |          |         |            |     |            | Figure 1). | The temperature | parameter | τ   | balances | the model’s |     |
| --- | ---------------- | -------- | ------- | ---------- | --- | ---------- | ---------- | --------------- | --------- | --- | -------- | ----------- | --- |
| In  | the first phase, | a neural | network | comprising |     | an encoder |            |                 |           |     |          |             |     |
enc(.) trailed by a projection head proj(.) is trained. While sensitivity to the similarity between samples [58].
the encoder is a sequential model, such as Long Short-Term In the second phase, the projection head is discarded, and
|        |        |          |     |            |      |             | the encoder | is frozen. | Using {x | ,y },i∈I | ={1,2,...,N}, |     | a   |
| ------ | ------ | -------- | --- | ---------- | ---- | ----------- | ----------- | ---------- | -------- | -------- | ------------- | --- | --- |
| Memory | (LSTM) | and TCN, | the | projection | head | is a fully- |             |            |          | i i      |               |     |     |
connected network. The encoder and the projection head new fully connected neural network is trained on top of the
analyze input sequences and generate 1-dimensional vectors frozenrepresentationsgeneratedbythefrozenencoderthrough
called representations z =proj(enc(x)),i∈I={1,2,...,N}. the minimization of a cross-entropy loss function.
|     |     | i   |     | i   |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
The representations are input to a supervised contrastive loss c) Incorporating Ordinality of the Engagement Levels:
|          |            |       |     |     |     |     | The different | levels of        | engagement | (from | disengaged | to          | fully |
| -------- | ---------- | ----- | --- | --- | --- | --- | ------------- | ---------------- | ---------- | ----- | ---------- | ----------- | ----- |
| function | as follows | [31]. |     |     |     |     |               |                  |            |       |            |             |       |
|          |            |       |     |     |     |     | engaged)      | follow a natural | order,     | which | is used by | researchers |       |
−1 exp(z ·z /τ) to annotate student engagement datasets. [18], [59] Despite
|     | L =∑ |     | ∑ log |     | i p | (1) |     |     |     |     |     |     |     |
| --- | ---- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|P(i)| ∑ exp(z i ·z a /τ) this,manycurrentmachinelearninganddeeplearningmethod-
|     |     | i∈I p∈P(i) |     | a∈A(i) |     |     |         |                     |     |             |      |             |     |
| --- | --- | ---------- | --- | ------ | --- | --- | ------- | ------------------- | --- | ----------- | ---- | ----------- | --- |
|     |     |            |     |        |     |     | ologies | approach engagement |     | measurement | as a | categorical |     |
A(i) is the set of all samples in the training set, excluding classificationproblem[6],[7].BuildinguponAbediandKhan
i, and P(i) is the set of all samples in A(i) that share the [12],whohavedevelopedordinalmodelsforengagementmea-

surement, our approach leverages and integrates the ordinality B. Experimental Setup
of the engagement variable, thereby viewing engagement
measurement as an ordinal classification problem followed
by contrastive learning. In the ordinal framework [39], a C- To extract the behavioral features (see Section III), the pre-
class classification problem is transformed into (C−1) binary trained OpenFace [57] was utilized. Additionally, the pre-
trained Emotion Face Alignment Network (EmoFAN) [60] on
classification problems, each differentiating between samples
theAffectfromtheInterNet(AffectNet)dataset[61]wasused
above or below a particular class; the first binary classifier
to extract the affect features and latent affective features.
differentiates between samples in class 0 and those with
class labels greater than 0, the second differentiates between In the supervised contrastive learning and ordinal frame-
samples in classes 0 and 1 and the remaining samples with work (see Section III), the auxiliary fully-connected network
class labels greater than 1, and so forth. At inference time responsible for the joint fusion of the latent affective feature
for a sample x i , the probability estimates of the (C−1) vectorswastrainedinthefirstphasealongsidetheencoderand
binaryclassifiers f c (.),c=0,1,...,C−2arecombinedtoyield projection head. This network consisted of two layers of sizes
C probability estimates for C classes, thereby facilitating 256×128 and 128×32. The performance of two sequential
appropriate inferences. The probabilities are calculated as: models was evaluated to serve as the encoder. In Long Short
Term Memory (LSTM), the best results were obtained with
 two layers with 256 hidden units. The optimal parameters for
1−f(y >0), if c=0,
 t
Temporal Convolution Network (TCN) were 8,256,16, and
f(y t =c)= f(y t >c−1)−f(y t >c), if 0<c<C−1, 0.1 for the number of levels, hidden units, kernel size, and
f(y
t >C−2), if c=C−1. dropout, respectively. The output of the final hidden state of
(2) the encoder was fed to a fully connected layer with 256×128
neurons as the projection head. In the second phase described
IV. EXPERIMENTSANDRESULTS
in Section III, two fully connected layers with 256×128
This section introduces the dataset used for evaluation, and 128×num classes neurons are used for inference. For non-
details the experimental setup, and presents the results under ordinalfour-classclassification,num classes was4,theactivation
differentconfigurations,alongsideacomparisonwithprevious functionwasSoftmax,andthelossfunctionwascross-entropy
methods. loss. Furthermore, a performance evaluation of the weighted
cross-entropy loss was conducted, where the weights were
A. DAiSEE Dataset determinedinverselyproportionaltothepercentageofsamples
in the dataset [35], [42]. For ordinal classification, where the
The dataset used in this study is DAiSEE [40], which
four-class classification problem is divided into three binary
comprises 9,068 video samples from 112 students, each last-
classificationproblems,num ,activationfunction,andthe
ing 10 seconds and recorded at a resolution of 640 × 480 classes
loss function for each binary classifiers were 1, sigmoid, and
pixels at 30 frames per second.The videos are annotated for
binary cross-entropy loss, respectively.
four affective states—engagement, boredom, confusion, and
frustration—eachcategorizedintofourlevelsofintensity.The Time-series augmentation techniques were applied to the
distribution of samples across engagement levels within the sequences of feature vectors including jittering, magnitude
train, validation, and test sets is detailed in Table II. This scaling, time shifting, permutation, and flipping [38]. Jittering
dataset has four engagement levels, labelled as 0,1,2 and 3. isachievedbyaddingGaussiannoisewithameanofzeroand
The distribution of samples for engagement levels 0 and 1 a standard deviation of one-tenth of the peak-to-peak value of
across train, validation, and test sets show high imbalance, the feature over consecutive frames. Magnitude scaling was
(e.g., only 4.93% of the test samples have levels 0 and 1). applied randomly with a relative scale of 0.75. Time shifting
The dataset’s train and validation sets are combined and are was implemented with five units at random. These parameters
used for model training, while the testing was conducted on wereselectedinsuchawayasnottochangethenatureofthe
1,784 video samples from the test set. signal in terms of engagement level. These techniques were
appliedrandomlytothesamplesinthetrainingandvalidation
TABLEII sets of the DAiSEE dataset to increase the total number of
DISTRIBUTIONOFSAMPLESACROSSVARIOUSENGAGEMENTLEVELSIN samples in the minority classes of 0 and 1 by a factor of ten,
THETRAINING,VALIDATION,ANDTESTINGSUBSETSOFTHEDAISEE
and the majority classes of 2 and 3 by a factor of one and
DATASET[40].
a half, giving the most optimal result. No data augmentation
level train validation test was applied to the test set to avoid information leakage.
0 2 23 4
The evaluation metrics were accuracy, class-specific preci-
1 213 143 84
2 2617 813 882 sion and recall, and confusion matrix. The experiments were
3 2494 450 814 implementedinPyTorch[62]andscikit-learn[63]onaserver
total 5358 1429 1784 with 64 GB of RAM and NVIDIA Tesla P100 PCIe 12 GB
GPU.

TABLEIII
TOTALACCURACY(OVERALLSAMPLESINALLCLASSES)ANDCLASS-SPECIFICPRECISIONSANDRECALLSOFDIFFERENTSETTINGSOFTHEPROPOSED
METHODONTHETESTSETOFTHEDAISEEDATASET,USINGDIFFERENTFEATURESETS,MODELS,ANDLOSSFUNCTIONS/TRAININGMETHODS,
ORDINALANDREGULARFOUR-CLASSCLASSIFICATION.VALUESHIGHLIGHTEDINBOLDREPRESENTTHEBESTRESULTS.
|     |     |     |     |     |     |     |     |     | Class0 |     | Class1 |     | Class2 | Class3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ------ | --- | ------ | --- | ------ | ------ |
Features Model LossFunction/Trainingmethod TotalAcc. Prec. Rec. Prec. Rec. Prec. Rec. Prec. Rec.
Affect+Behavioral LSTM (a)Cross-entropy 0.6110 0 0 0.1034 0.0741 0.6314 0.6860 0.6260 0.5869
Affect+Behavioral LSTM (b)Class-weightedcross-entropy 0.5710 0.0270 0.2500 0.1063 0.0610 0.5840 0.6910 0.6180 0.4929
Affect+Behavioral+Latent LSTM (a)Cross-entropy 0.5925 0 0 0.1147 0.0864 0.6250 0.6410 0.5945 0.5945
Affect+Behavioral+Latent LSTM (b)Class-weightedcross-entropy 0.5746 0.0833 0.2500 0.0577 0.0370 0.6051 0.6350 0.5815 0.5650
Affect+Behavioral+Latent LSTM (c)Contrastive+Cross-entropy 0.6297 0 0 0 0 0.6347 0.7166 0.6307 0.6023
Affect+Behavioral+Latent LSTM (d)Contrastive+Class-weightedcross-entropy 0.6220 0 0 0.1100 0.0247 0.6280 0.7080 0.6290 0.5910
Affect+Behavioral+Latent LSTM (e)Contrastive+Cross-entropy(Augmented) 0.6295 0 0 0.3750 0.3214 0.6762 0.6179 0.6109 0.6769
Affect+Behavioral+Latent LSTM (f)Contrastive+Cross-entropy(Augmented)(Ordinal) 0.6570 0 0 0.3596 0.3810 0.6843 0.6587 0.6608 0.6867
Affect+Behavioral TCN (a)Cross-entropy 0.6000 0 0 0.0488 0.0246 0.6400 0.6600 0.5950 0.6060
Affect+Behavioral TCN (b)Class-weightedcross-entropy 0.5711 0 0 0.0256 0.0123 0.6250 0.5570 0.5560 0.6470
Affect+Behavioral TCN (c)Contrastive+Cross-entropy 0.6030 0 0 0.0540 0.0247 0.6205 0.7142 0.6107 0.5431
Affect+Behavioral TCN (d)Contrastive+Class-weightedcross-entropy 0.5827 0 0 0.0106 0.0123 0.6280 0.6710 0.6080 0.5470
Affect+Behavioral+Latent TCN (a)Cross-entropy 0.6050 0 0 0.1315 0.0617 0.6201 0.6780 0.6127 0.5842
Affect+Behavioral+Latent TCN (a’)Cross-entropy(Augmented)(Ordinal) 0.6754 0 0 0.3617 0.2024 0.6667 0.7574 0.7123 0.6388
Affect+Behavioral+Latent TCN (b)Class-weightedcross-entropy 0.5870 0 0 0.0106 0.0123 0.6283 0.67131 0.6080 0.5470
Affect+Behavioral+Latent TCN (c)Contrastive+Cross-entropy 0.5990 0.5000 0.2500 0 0 0.6110 0.6990 0.6050 0.5520
Affect+Behavioral+Latent TCN (d)Contrastive+Class-weightedcross-entropy 0.5873 0 0 0.2090 0.0740 0.6160 0.6480 0.5890 0.5760
Affect+Behavioral+Latent TCN (e)Contrastive+Cross-entropy(Augmented) 0.6547 0 0 0.4386 0.2976 0.6693 0.6769 0.6570 0.6708
Affect+Behavioral+Latent TCN (f)Contrastive+Cross-entropy(Augmented)(Ordinal) 0.6732 0 0 0.4754 0.3452 0.6902 0.6995 0.6711 0.6818
TABLEIV
THECONFUSIONMATRICESONTHETESTSETOFDAISEEDATASETFORPREVIOUS(A)RESNET+TCN[10]AND(B)AFFECTIVEANDBEHAVIORAL
FEATURES+ORDINALTCN[12]APPROACHES,ANDTWOSETTINGSOFTHEPROPOSEDMETHOD,ORDINALFOUR-CLASSCLASSIFICATIONUSING
CONTRASTIVELOSSWITHDATAAUGMENTATIONUSING(C)LSTMAND(D)TCN.VALUESHIGHLIGHTEDINBOLDREPRESENTTHEBESTRESULTS.
predicted labels  predicted labels  predicted labels  predicted labels

|     |     |      |       |     |      |     |     |         |     |     |     |         |     |     |
| --- | --- | ---- | ----- | --- | ---- | --- | --- | ------- | --- | --- | --- | ------- | --- | --- |
|     |     |   0  | 1  2  | 3   |   0  | 1   | 2   | 3    0  | 1   | 2   | 3   |   0  1  | 2   | 3   |

el s 0  0  0  4  0  0  1  0  3  0  0  0  2  2  0  0  0  1  2  1
b
e l a 1  0  0  64  20  1  1  21  48  14  1  0  32  35  17  1  0  29  34  21
u
r 2  0  0  616  266  2  10  0  669  203  2  0  31  581  270  2  2  13  617  250
t
3  0  0  290  524  3  0  3  300  511  3  0  24  231  559  3  0  18  241  555
|     |     |     |      |     |     |      |     |     |      |     |     |     |      |     |
| --- | --- | --- | ---- | --- | --- | ---- | --- | --- | ---- | --- | --- | --- | ---- | --- |
|     |     |     | (a)  |     |     | (b)  |     |     | (c)  |     |     |     | (d)  |     |

C. Results noting that for classes 1 and 3, LSTM, row (f) in Table
|     |     |     |     |     |     |     |     | III, outperformed |     | TCN | in terms | of recall. |     | Across different |
| --- | --- | --- | --- | --- | --- | --- | --- | ----------------- | --- | --- | -------- | ---------- | --- | ---------------- |
TableIIIoutlinesanablationstudyfortheproposedmethod,
combinationsoffeaturesandmodels,contrastivelearningcon-
including total accuracy over all samples in all classes and sistently outperformed traditional learning with cross-entropy
| class-specific | precisions |     | and recalls | of     | different  | settings | of      |               |         |               |          |            |             |                  |
| -------------- | ---------- | --- | ----------- | ------ | ---------- | -------- | ------- | ------------- | ------- | ------------- | -------- | ---------- | ----------- | ---------------- |
|                |            |     |             |        |            |          |         | loss, as      | evident | from          | rows (a) | and (c).   | The results | deteriorate      |
| the proposed   | method     | on  | the test    | set of | the DAiSEE |          | dataset |               |         |               |          |            |             |                  |
|                |            |     |             |        |            |          |         | when weighted |         | cross-entropy |          | is applied | to          | both contrastive |
[40], using different feature sets, models, and loss functions and traditional learning, as seen in rows (a) and (b), and rows
| / training | methods. | Table | III shows | that | the | model’s | perfor- |         |           |     |          |                  |     |              |
| ---------- | -------- | ----- | --------- | ---- | --- | ------- | ------- | ------- | --------- | --- | -------- | ---------------- | --- | ------------ |
|            |          |       |           |      |     |         |         | (c) and | (d). This | is  | due to a | severe imbalance |     | in classes 0 |
manceisnotablysuperiorwhenutilizingallfeaturescompared and 1 in the dataset. Incorporating data augmentation in con-
| to excluding | latent | affective | features. | This | highlights |     | the im- |     |     |     |     |     |     |     |
| ------------ | ------ | --------- | --------- | ---- | ---------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- |
trastivelearningandtrainingmodelsintheordinalframework
| portance | of jointly | fusing | latent | affective | features, | employing |     |               |          |     |              |     |          |             |
| -------- | ---------- | ------ | ------ | --------- | --------- | --------- | --- | ------------- | -------- | --- | ------------ | --- | -------- | ----------- |
|          |            |        |        |           |           |           |     | significantly | improved |     | the results, | as  | observed | in rows (c) |
an auxiliary network, and concatenating them with affect and and (e), and (e) and (f). This underscores the importance of
| behavioral | features | to construct | feature |     | vectors. |     |     |     |     |     |     |     |     |     |
| ---------- | -------- | ------------ | ------- | --- | -------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
appropriatetimeseriesaugmentationtechniquesincontrastive
The overall superiority of TCN over LSTM is attributed learning and incorporating engagement ordinality in model
to TCN’s ability to handle long sequences and mitigate issues design.Althoughrow(a′)withcross-entropylossfunctionand
relatedtoexploding/vanishinggradients.However,itisworth

TABLEV niques, such as attention mechanisms [15], [44] or techniques
ENGAGEMENTLEVELCLASSIFICATIONACCURACYONTHETESTSETOF such as weighted loss functions [10], [42] to handle class
THEDAISEEDATASETUSINGTHEBESTSETTINGOFTHEPROPOSED
confusion and class imbalance challenges in the engagement
METHODANDTHEPREVIOUSMETHODS.
measurement problem.
Method Accuracy
V. CONCLUSION
3D CNN [40] 0.4810
Inflated 3D-CNN [42] 0.5240
This paper introduced a novel approach for engagement
behavioral features + Support Vector Machine 0.5575
measurement from videos, specifically addressing class con-
3D-CNN + LSTM [10] 0.5660
fusion and class imbalance challenges in the field. Utilizing
Long-term Recurrent CNN [40] 0.5790
supervised contrastive learning with augmentation techniques
Hybrid R(2+1)D and spatio-temporal block [64] 0.5862
in an ordinal setting, sequential models were successfully
Functional features + Random Forest 0.5909
trained for feature-based engagement measurement, demon-
ResNet-50 with LSTM with Attention [15] 0.5880
stratingtheireffectivenessonapubliclyavailableengagement
3D-CNN + TCN [10] 0.5990
measurementvideodataset.Movingforward,weaimtoextend
behavioral features + LSTM with attention [17] 0.6000
our evaluations to other student engagement measurement
2D ResNet + LSTM [10] 0.6150
datasetscontainingothermodalities(e.g.,speech)andexplore
behavioral features + Neural Turing Machine [26] 0.6130
otherapplications,suchaspatientengagementinvirtualreha-
3D DenseNet with Attention [44] 0.6360
bilitation.Futureresearchendeavorswillinvolveincorporating
ResNet + TCN [10] 0.6390
audio data and contextual information, such as the progress
ShuffleNet [43] 0.6390
and barriers in educational and rehabilitation programs, to en-
PANet + STformer [65] 0.6400
able comprehensive engagement measurement, encompassing
EfficientNet + TCN [45] 0.6467
cognitive and context-oriented engagement assessments.
Self-Supervised FMAE [53] 0.6474
ViT-TCN (pre-trained) [53] 0.6558
REFERENCES
affectiveandbehavioralfeatures+OrdinalTCN[12] 0.6740
EfficientNet + LSTM [45] 0.6748
[1] X.Xie,K.Siau,andF.F.-H.Nah,“Covid-19pandemic–onlineeducation
Proposed 0.6732 in the new normal and the next normal,” Journal of information
technologycaseandapplicationresearch,vol.22,no.3,pp.175–187,
2020.
[2] K.Dickinson,K.Caldwell,E.Graviss,D.Nguyen,M.Awad,J.Olasky,
augmentation in the ordinal setting achieves the highest accu- S. Tan, J. Winer, K. Pei, A. E. T. Committee et al., “Perceptions and
racy, the contrastive learning approach with augmentation in behaviorsoflearnerengagementwithvirtualeducationalplatforms,”The
AmericanJournalofSurgery,vol.224,no.1,pp.371–374,2022.
theordinalsetting(row(f))achievesthehighestprecisionand
[3] B. Hollister, P. Nair, S. Hill-Lindsay, and L. Chukoskie, “Engagement
recallinclasses1and2alongsideacompetitiveaccuracy.This in online learning: student attitudes and behavior during covid-19,” in
indicatesthesuccessoftheproposedmethodinaddressingthe FrontiersinEducation,vol.7. FrontiersMediaSA,2022,p.851019.
[4] U. Dogan, “Student engagement, academic self-efficacy, and academic
class imbalance problem and reducing class confusion.
motivationaspredictorsofacademicperformance,”TheAnthropologist,
Table IV shows the confusion matrices of (a) one of the vol.20,no.3,pp.553–561,2015.
previous end-to-end approaches ResNet + TCN [10], (b) one [5] C.Thomas,K.Sarma,S.Gajula,andD.Jayagopi,“Automaticprediction
ofpresentationstyleandstudentengagementfromvideos,”Computers
ofthepreviousfeature-basedapproaches[12],andtwosettings
andEducation:ArtificialIntelligence,p.100079,2022.
oftheproposedmethod,ordinalfour-classclassificationusing [6] S. S. Khan, A. Abedi, and T. Colella, “Inconsistencies in measuring
contrastive loss with data augmentation using (c) LSTM and studentengagementinvirtuallearning-acriticalreview,”2022.
[7] S. N. Karimah and S. Hasegawa, “Automatic engagement estimation
(d)TCNasthesequentialmodelonthetestsetoftheDAiSEE
in smart education/learning settings: a systematic review of engage-
dataset.FromTableIV,theproposedmethodin(c)issuperior mentdefinitions,datasets,andmethods,”SmartLearningEnvironments,
to the previous methods in the classification of the samples vol.9,no.1,pp.1–48,2022.
[8] G. M. Sinatra, B. C. Heddy, and D. Lombardi, “The challenges of
in classes 1 and 3, showing its superiority in handling class
definingandmeasuringstudentengagementinscience,”pp.1–13,2015.
imbalance and class confusion in the problem of engagement
[9] S.D’Mello,E.Dieterle,andA.Duckworth,“Advanced,analytic,auto-
measurement. However, when it comes to the classification of mated(aaa)measurementofengagementduringlearning,”Educational
class 2, TCN in (d) is superior to LSTM in (c). psychologist,vol.52,no.2,pp.104–123,2017.
[10] A.AbediandS.Khan,“Improvingstate-of-the-artindetectingstudent
Table V provides comparisons of engagement level clas- engagementwithresnetandtcnhybridnetwork,”in202118thConfer-
sification accuracy on the test set of the DAiSEE dataset enceonRobotsandVision(CRV). IEEE,2021,pp.151–157.
using the previous methods and the best setting of the pro- [11] S. S. K. Ali Abedi, “Detecting disengagement in virtual learning as
ananomalyusingtemporalconvolutionalnetworkautoencoder,”Signal,
posed method. The proposed method surpasses the majority
ImageandVideoProcessing,2023.
of previous approaches, except for marginal improvement [12] A.AbediandS.S.Khan,“Affect-drivenordinalengagementmeasure-
of EfficientNet + LSTM [45] and affective and behavioral mentfromvideos,”MultimediaToolsandApplications,2023.
[13] I. Dave, R. Gupta, M. N. Rizve, and M. Shah, “Tclr: Temporal con-
features + Ordinal TCN [12]. Nevertheless, it outperforms all
trastivelearningforvideorepresentation,”ComputerVisionandImage
other prior methods, most of which utilized specialized tech- Understanding,vol.219,p.103406,2022.

[14] D. Dresvyanskiy, W. Minker, and A. Karpov, “Deep learning based Conference on Artificial Intelligence, vol. 37, no. 4, 2023, pp. 4534–
engagementrecognitioninhighlyimbalanceddata,”inSpeechandCom- 4542.
puter: 23rd International Conference, SPECOM 2021, St. Petersburg, [33] K. Zha, P. Cao, Y. Yang, and D. Katabi, “Supervised contrastive
Russia,September27–30,2021,Proceedings23. Springer,2021,pp. regression,”arXivpreprintarXiv:2210.01189,2022.
166–178. [34] V. Suresh and D. C. Ong, “Not all negatives are equal: Label-aware
[15] J.Liao,Y.Liang,andJ.Pan,“Deepfacialspatiotemporalnetworkfor contrastive loss for fine-grained text classification,” arXiv preprint
engagementpredictioninonlinelearning,”AppliedIntelligence,vol.51, arXiv:2109.05427,2021.
no.10,pp.6609–6621,2021. [35] Z.Jiang,T.Chen,T.Chen,andZ.Wang,“Improvingcontrastivelearning
[16] X. Ai, V. S. Sheng, and C. Li, “Class-attention video transformer on imbalanced data via open-world sampling,” Advances in Neural
forengagementintensityprediction,”arXivpreprintarXiv:2208.07216, InformationProcessingSystems,vol.34,pp.5997–6009,2021.
2022. [36] J. A. Russell, “A circumplex model of affect.” Journal of personality
[17] T. Huang, Y. Mei, H. Zhang, S. Liu, and H. Yang, “Fine-grained andsocialpsychology,vol.39,no.6,p.1161,1980.
engagementrecognitioninonlinelearningenvironment,”in2019IEEE [37] M. Dewan, M. Murshed, and F. Lin, “Engagement detection in online
9thInternationalConferenceonElectronicsInformationandEmergency learning: a review,” Smart Learning Environments, vol. 6, no. 1, pp.
Communication(ICEIEC). IEEE,2019,pp.338–341. 1–20,2019.
[18] J. Whitehill, Z. Serpell, Y.-C. Lin, A. Foster, and J. Movellan, “The [38] B.K.IwanaandS.Uchida,“Anempiricalsurveyofdataaugmentation
facesofengagement:Automaticrecognitionofstudentengagementfrom for time series classification with neural networks,” Plos one, vol. 16,
facialexpressions,”IEEETransactionsonAffectiveComputing,vol.5, no.7,p.e0254841,2021.
no.1,pp.86–98,2014. [39] E.FrankandM.Hall,“Asimpleapproachtoordinalclassification,”in
[19] B.Booth,A.Ali,S.Narayanan,I.Bennett,andA.Farag,“Towardactive MachineLearning:ECML2001:12thEuropeanConferenceonMachine
and unobtrusive engagement assessment of distance learners,” in 2017 Learning Freiburg, Germany, September 5–7, 2001 Proceedings 12.
SeventhInternationalConferenceonAffectiveComputingandIntelligent Springer,2001,pp.145–156.
Interaction(ACII). IEEE,2017,pp.470–476. [40] A. Gupta et al., “Daisee: Towards user engagement recognition in
[20] A. Kaur, A. Mustafa, L. Mehta, and A. Dhall, “Prediction and lo- thewild,”arXivpreprintarXiv:1609.01885,2016.[Online].Available:
calization of student engagement in the wild,” in 2018 Digital Image https://arxiv.org/abs/1609.01885
Computing: Techniques and Applications (DICTA). IEEE, 2018, pp. [41] L.Geng,M.Xu,Z.Wei,andX.Zhou,“Learningdeepspatiotemporal
1–8. feature for engagement recognition of online courses,” in 2019 IEEE
[21] X. Niu, H. Han, J. Zeng, X. Sun, S. Shan, Y. Huang, S. Yang, SymposiumSeriesonComputationalIntelligence(SSCI). IEEE,2019,
and X. Chen, “Automatic engagement prediction with gap feature,” in pp.442–447.
Proceedingsofthe20thACMInternationalConferenceonMultimodal [42] H. Zhang, X. Xiao, T. Huang, S. Liu, Y. Xia, and J. Li, “An novel
Interaction,2018,pp.599–603. end-toend network for automatic student engagement recognition,” in
[22] D. Fedotov, O. Perepelkina, E. Kazimirova, M. Konstantinova, and 2019IEEE9thInternationalConferenceonElectronicsInformationand
W. Minker, “Multimodal approach to engagement and disengagement EmergencyCommunication(ICEIEC). IEEE,2019,pp.342–345.
detection with highly imbalanced in-the-wild data,” in Proceedings of [43] Y.Hu,Z.Jiang,andK.Zhu,“Anoptimizedcnnmodelforengagement
theWorkshoponModelingCognitiveProcessesfromMultimodalData, recognition in an e-learning environment,” Applied Sciences, vol. 12,
2018,pp.1–9. no.16,p.8007,2022.
[23] C.Thomas,N.Nair,andD.Jayagopi,“Predictingengagementintensity [44] N. Mehta, S. Prasad, S. Saurav, R. Saini, and S. Singh, “Threedimen-
inthewildusingtemporalconvolutionalnetwork,”inProceedingsofthe sionaldensenetself-attentionneuralnetworkforautomaticdetectionof
20th ACM International Conference on Multimodal Interaction, 2018, student’sengagement,”AppliedIntelligence,pp.1–21,2022.
pp.604–610. [45] T. Selim, I. Elkabani, and M. Abdou, “Students engagement level
[24] X. Chen, L. Niu, A. Veeraraghavan, and A. Sabharwal, “Faceen- detectioninonlinee-learningusinghybridefficientnetb7togetherwith
gage:robustestimationofgameplayengagementfromuser-contributed tcn,lstm,andbi-lstm,”IEEEAccess,vol.10,pp.99573–99583,2022.
(youtube)videos,”IEEETransactionsonAffectiveComputing,2019. [46] M. Singh, X. Hoque, D. Zeng, Y. Wang, K. Ikeda, and A. Dhall, “Do
[25] J. Wu, B. Yang, Y. Wang, and G. Hattori, “Advanced multi-instance ihaveyourattention:Alargescaleengagementpredictiondatasetand
learningmethodwithmulti-featuresengineeringandconservativeopti- baselines,”arXivpreprintarXiv:2302.00431,2023.
mization for engagement intensity prediction,” in Proceedings of the [47] F.M.Shiri,T.Perumal,N.Mustapha,R.Mohamed,M.A.B.Ahmadon,
2020 International Conference on Multimodal Interaction, 2020, pp. and S. Yamaguchi, “Recognition of student engagement and affective
777–783. states using convnextlarge and ensemble gru in e-learning,” Preprint,
[26] X.Ma,M.Xu,Y.Dong,andZ.Sun,“Automaticstudentengagementin 2023.
onlinelearningenvironmentbasedonneuralturingmachine,”Interna- [48] M. Li, X. Zhuang, L. Bai, and W. Ding, “Multimodal graph learning
tionalJournalofInformationandEducationTechnology,vol.11,no.3, basedon3dhaarsemi-tightframeletforstudentengagementprediction,”
pp.107–111,2021. InformationFusion,vol.105,p.102224,2024.
[27] O. Copur, M. Nakıp, S. Scardapane, and J. Slowack, “Engagement [49] X. Li, W. Zhu, Q. Li, C. Hou, and Y. Zhang, “Re-distributing
detection with multi-task training in e-learning environments,” in In- facialfeaturesforengagementpredictionwithmoderntcn,”Computers,
ternational Conference on Image Analysis and Processing. Springer, Materials & Continua, vol. 81, no. 1, pp. 369–391, 2024. [Online].
2022,pp.411–422. Available:https://www.techscience.com/cmc/v81n1/58326
[28] S.Mandia,R.Mitharwal,andK.Singh,“Automaticstudentengagement [50] Y. Liu, W. Tan, and L. He, “Msc-trans: A multi-feature-fusion
measurement using machine learning techniques: A literature study of network with encoding structure for student engagement detection,”
dataandmethods,”MultimediaToolsandApplications,vol.83,no.16, IEEETransactionsonLearningTechnologies,2024,preprint.[Online].
pp.49641–49672,2024. Available:https://www.ivysci.com/journals/1939-1382
[29] T.Chen,S.Kornblith,M.Norouzi,andG.Hinton,“Asimpleframework [51] F. M. Shiri, E. Ahmadi, M. Rezaee, and T. Perumal, “Detection of
forcontrastivelearningofvisualrepresentations,”inProceedingsofthe student engagement in e-learning environments using efficientnetv2-
InternationalConferenceonMachineLearning(ICML). PMLR,2020, l together with rnn-based models,” Journal on Artificial Intelligence,
pp.1597–1607. vol.6,2024.
[30] S. S. Khan, Z. Shen, H. Sun, A. Patel, and A. Abedi, “Supervised [52] R. Das and S. Dev, “Enhancing frame-level student engagement clas-
contrastive learning for detecting anomalous driving behaviours from sificationthroughknowledgetransfertechniques,”AppliedIntelligence,
multimodal videos,” in 2022 19th Conference on Robots and Vision vol.54,pp.2263–2276,2024.
(CRV). IEEE,2022,pp.16–23. [53] W.L.Zhang,R.S.Jia,H.Wang,C.Y.Che,andH.M.Sun,“Aself-
[31] P. Khosla, P. Teterwak, C. Wang, A. Sarna, Y. Tian, P. Isola, supervised learning network for student engagement recognition from
A. Maschinot, C. Liu, and D. Krishnan, “Supervised contrastive facialexpressions,”IEEETransactionsonCircuitsandSystemsforVideo
learning,”2020.[Online].Available:https://arxiv.org/abs/2004.11362 Technology,2024.
[32] D. Luo, W. Cheng, Y. Wang, D. Xu, J. Ni, W. Yu, X. Zhang, [54] A. Abedi and S. S. Khan, “Engagement measurement based on facial
Y. Liu, Y. Chen, H. Chen et al., “Time series contrastive learning landmarks and spatial-temporal graph convolutional networks,” in Pat-
with information-aware augmentations,” in Proceedings of the AAAI ternRecognition,A.Antonacopoulos,S.Chaudhuri,R.Chellappa,C.-

L. Liu, S. Bhattacharya, and U. Pal, Eds. Cham: Springer Nature
Switzerland,2025,pp.321–338.
[55] A.Abedi,C.Thomas,D.B.Jayagopi,andS.S.Khan,“Bagofstates:
A non-sequential approach to video-based engagement measurement,”
arXivpreprintarXiv:2301.06730,2023.
[56] C.Ranti,W.Jones,A.Klin,andS.Shultz,“Blinkratepatternsprovidea
reliablemeasureofindividualengagementwithscenecontent,”Scientific
reports,vol.10,no.1,pp.1–10,2020.
[57] T. Baltrusaitis et al., “Openface 2.0: Facial behavior analysis toolkit,”
in 2018 13th IEEE International Conference on Automatic Face and
GestureRecognition(FG2018),2018.
[58] F.WangandH.Liu,“Understandingthebehaviourofcontrastiveloss,”
in Proceedings of the IEEE/CVF conference on computer vision and
patternrecognition,2021,pp.2495–2504.
[59] G. N. Yannakakis, R. Cowie, and C. Busso, “The ordinal nature of
emotions: An emerging approach,” IEEE Transactions on Affective
Computing,vol.12,no.1,pp.16–35,2018.
[60] A. Toisoul, A. Dhall, R. Goecke, T. Gedeon, and M. Wagner,
“Estimation of continuous valence and arousal levels from faces in
naturalisticconditions,”NatureMachineIntelligence,vol.3,no.1,pp.
42–50, 2021. [Online]. Available: https://doi.org/10.1038/s42256-020-
00285-2
[61] A.Mollahosseini,B.Hasani,andM.H.Mahoor,“Affectnet:Adatabase
for facial expression, valence, and arousal computing in the wild,” in
IEEE,2017.
[62] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan,
T. Killeen, Z. Lin, N. Gimelshein, L. Antiga et al., “Pytorch: An
imperative style, high-performance deep learning library,” Advances in
neuralinformationprocessingsystems,vol.32,2019.
[63] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion,
O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg et al.,
“Scikit-learn: Machine learning in python,” the Journal of machine
Learningresearch,vol.12,pp.2825–2830,2011.
[64] G.Sathisha,C.K.Subbaraya,andG.K.Ravikumar,“FacialExpression
Recognition in Video Using 3D-CNN Deep Features Discrimination,”
in 2024 3rd International Conference for Innovation in Technology,
INOCON2024. InstituteofElectricalandElectronicsEngineersInc.,
2024.
[65] R. Su, L. He, and M. Luo, “Leveraging part-and-sensitive attention
networkandtransformerforlearnerengagementdetection,”Alexandria
EngineeringJournal,vol.107,pp.198–204,112024.