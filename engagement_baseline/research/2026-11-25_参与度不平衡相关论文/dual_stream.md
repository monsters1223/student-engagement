Dual-Stream Decoupled Learning for Imbalanced
Student Engagement Recognition
Wenhao Liao
Shenzhen University
Yuanyuan Wang
Shenzhen University
Xinwei Zhai
Shenzhen University
Sineng Yan
Shenzhen University
Eugene Yujun Fu
Education University of Hong Kong
Research Article
Keywords: Student engagement recognition, Class imbalance, Decoupled learning, Affective state, Online
learning
Posted Date: April 24th, 2026
DOI: https://doi.org/10.21203/rs.3.rs-9268918/v1
License:   This work is licensed under a Creative Commons Attribution 4.0 International License.
Read Full License
Additional Declarations: No competing interests reported.

Dual-Stream Decoupled Learning for Imbalanced
Student Engagement Recognition
Wenhao Liao1, Yuanyuan Wang1*, Xinwei Zhai1, Sineng Yan1,
Eugene Yujun Fu2
1Shenzhen University, Shenzhen, China.
2The Education University of Hong Kong, Hong Kong S.A.R., China.
*Corresponding author(s). E-mail(s): yywang@szu.edu.cn;
Contributing authors: liaowenhao23@email.szu.edu.cn;
zhaixinwei2022@email.szu.edu.cn; yansineng2023@email.szu.edu.cn;
eugenefu@eduhk.hk;
Abstract
Accurate recognition of student engagement in online learning is essential for
evaluating and optimizing learning outcomes. Although extensive psychologi-
cal research has demonstrated the validity of incorporating affective states into
engagement assessment, most existing methods rely solely on spatiotemporal
features,insufficientlyrepresentingstudentengagementparticularlyinthecom-
plex context of online learning. To bridge this gap, the proposed dual-stream
architecture integrates spatiotemporal and affective features, jointly contribut-
ing to more comprehensive representations for student engagement recognition.
Beyondtheissueofengagementrepresentation,theclassimbalanceprevalentin
unconstrained online learning often leads to the severe misclassification of dis-
engagedminoritystudents,therebycompromisingeducators’trustinautomated
recognition. Recognizing that class imbalance primarily affects the discrimi-
native weights of classification rather than underlying feature representations,
we further decouple representation learning from classification in the training
process. By freezing the dual-stream features extracted during representation
learning and optimizing classification boundary through margin calibration,
our decoupled learning method avoids the potential representation degrada-
tion induced by existing coupled imbalance learning methods, and is thus more
effective for addressing class imbalance. Extensive experiments demonstrate
that the proposed method achieves superior overall performance while signifi-
cantlyenhancingminorityclassrecognition,contributingtoimbalancedstudent
engagement recognition.
1

Keywords:Studentengagementrecognition,Classimbalance,Decoupledlearning,
Affectivestate,Onlinelearning
1 Introduction
Student engagement is a multi-dimensional construct that encompasses behavioral,
emotional, and cognitive dimensions, which collectively reflect the involvement in
the learning process [1]. Accurate recognition of student engagement is essential
for evaluating and optimizing learning outcomes [2]. With the rapid expansion of
online learning, traditional evaluation frameworks based on attendance or observa-
tion are increasingly insufficient for quantifying student engagement in this context
[3]. The shift from physical to online paradigm prompted extensive exploration into
computer-based recognition methods.
Neural networks have demonstrated their effectiveness in feature representation
for recognizing student engagement in online learning. Convolutional neural network
(CNN) architectures such as ResNet, MobileNet and ShuffleNet are adept at captur-
ing local spatial features (e.g., expressions and posture) and have been extensively
employedinstudentengagementrecognitiontask[4–6].Someresearchersalsointegrate
CNNs with sequence modeling networks, such as Long Short-Term Memory (LSTM)
and Temporal Convolutional Network (TCN), to capture both spatial and temporal
features [7, 8]. Additionally, as a new network architecture that extracts global con-
textual information, Transformer has also been widely applied in recognizing student
engagement [9–11]. It supports sequence data processing, and retains temporal and
spatialinformationaboutstudentengagementthroughpositionencoding,thusaiding
in the understanding of the continuous evolution of behavior patterns.
Despite the effective representation capabilities of these neural network architec-
tures, most existing methods rely solely on spatiotemporal features, insufficiently
representing student engagement. In student engagement representation, psychologi-
cal research has demonstrated the validity of incorporating affective states [12, 13].
Spatiotemporal features capture broad engagement patterns from external behav-
ioral dynamics such as head postures and body movements, while affective features
reflect the understanding of internal emotional states. The integration of these two
features allows for the construction of more comprehensive representation of student
engagement, particularly in the complex context of online learning.
Beyond the necessity for comprehensive feature representations, the practical per-
formance of student engagement recognition is often compromised by severe class
imbalance in unconstrained online learning environments. The accurate recognition
of minority classes such as disengaged students, is crucial for allowing immediate
interventions to redirect students’ attention and provide pedagogical support. To
alleviate the decision bias caused by the long-tail distribution, one major research
direction focuses on data distribution rebalancing, which is achieved by adjusting
the sample proportions of different classes within the training dataset [14–16]. These
2

methodsincludingoversampling,undersamplingandtheSyntheticMinorityOversam-
pling Technique (SMOTE), serve as a universal preprocessing step that is compatible
with a wide variety of algorithmic frameworks. Unlike data distribution rebalancing,
cost-sensitive loss reweighting is assigning higher penalties for misclassification to the
minorityclasswithinthelossfunction,whichguidesthemodeltoprioritizetheminor-
ityclassduringtraining.Someresearchersexploredthisdirectionwithoutalteringthe
original data distribution, thereby avoiding potential overfitting or information loss
that may arise from resampling [7, 17].
However,theseprevalentimbalancelearningmethodsinstudentengagementrecog-
nition present specific limitations when applied to deep neural networks. Resampling
frequentlyleadstooverfittingonminorityclasses[18],whileincreasingthelossweights
for minority classes may induce instability during the optimization process, particu-
larly in severe class imbalance [19]. Therefore, it is necessary to explore more effective
methodsforaddressingthisissueinstudentengagementrecognition.Decoupledlearn-
ing, as an emerging paradigm that separates representation learning from classifier
optimization, builds on the insight of classifier-centric imbalance effects [20]. This
two-stage paradigm enables the backbone to capture high-quality features from the
originaldatadistributionwhileoptimizingclassifierforbalancedprediction,avoidsthe
potential representation degradation induced by existing coupled imbalance learning
methods, thus is more effectively alleviate the impact of class imbalance.
In this research, we propose a novel decoupled learning method with dual-stream
architecture that extracts and fuses both spatiotemporal and affective features for
student engagement recognition. The overall learning process is decoupled into rep-
resentation learning and classification. In representation learning, the backbone is
standardlytrainedontheoriginaldatadistributiontoobtainthefusedfeature.Specif-
ically, the spatiotemporal feature stream employs Video Transformer initialized with
joint image-video pretraining to capture spatiotemporal information from videos of
students’ online learning. Considering the high dimensionality of these extracted fea-
tures,averagepoolingacrosstemporalandspatialdimensionsisthenappliedtoobtain
theaggregatedvideorepresentationasthespatiotemporalfeature.Simultaneously,the
affective feature stream extracts representations based on both continuous affective
dimensions and discrete emotion categories. The features from these two streams are
fused to construct comprehensive representations of student engagement. In classifi-
cation, the fused features extracted by the frozen dual-stream backbone are leveraged
to retrain the classifier through margin calibration. By focusing optimization solely
on the classification boundary, this stage enables more balanced prediction without
compromising representation generalization.
Experimental results and analysis demonstrate that our method has the following
contributions:
•
Effectivedual-streamfeatureofstudentengagementrecognition.Wesystematically
integrate spatiotemporal features and affective features to construct more compre-
hensive representations, achieving remarkable performance and improvements over
single-stream baselines.
3

•
Novel margin calibration in decoupled learning for class imbalance. To the best of
our knowledge, our work is the first to address class imbalance in student engage-
mentrecognitionfromtheperspectiveofdecoupledlearning.Byfreezingthetrained
backboneandadaptivelyadjustingdecisionboundariesthroughmargincalibration,
this method effectively mitigates decision bias towards majority classes.
•
Comprehensive evaluations on the effectiveness and generalization of the proposed
method. Experimental results validate that our method maintains superior overall
accuracy while improving the recognition of challenging minority classes.
2 Related Works
2.1 Student Engagement Recognition
Research on student engagement recognition has evolved from traditional manual
assessments to automated recognition methods. Before the integration of artificial
intelligence into educational settings, researchers relied heavily on manual evalua-
tions, including self-reports, rating scales, and observation checklists. Although these
methodseffectivelycapturestudentengagementinsmall-scalesettings,theyareoften
subjective and time-consuming. With the rapid expansion of online education, real-
timeobservationforengagementassessmenthasbecomeincreasinglyimpractical.This
pedagogicalshiftpromptedextensiveexplorationintoautomatedrecognitionmethods,
transitioning the field into the data-driven era.
In the early stages of student engagement recognition, constrained by limited
data availability, researchers primarily used self-constructed or small-scale datasets.
Inconsistencies in data collection environments and annotation standards resulted in
insufficient model generalization and unfair baseline comparisons. Considering these
limitations, the large-scale public video dataset specifically designed for online learn-
ingwasintroduced,providingareplicablebenchmarkfortheevaluationofalgorithms
[21]. Researchers have extensively explored automated student engagement recogni-
tion based on hand-crafted representations or deep learning architectures, such as
Convolutional Neural Network (CNN) and Transformer.
2.1.1 Hand-Crafted Representations
The methods of student engagement recognition based on hand-crafted features are
driven by prior knowledge, where researchers manually design and extract features
that represent engagement according to disciplinary foundations such as pedagogi-
cal and psychological theories. These features are subsequently fed into classifiers for
automated identification, which commonly include Support Vector Machine (SVM),
Random Forests (RF), and Hidden Markov Models (HMM). The methods based on
hand-crafted features present significant advantages in interpretability. For instance,
early studies demonstrated the effectiveness of extracting Facial Action Units (FAUs)
to correlate expressions with student engagement [22]. Building on this, [23] proposed
a more comprehensive representation by integrating multi-dimensional behavioral
dynamics, including gaze tracking, FAUs, and head posture. Recognizing the deep
4

coupling between engagement and internal emotional states, [24] further devel-
oped an affect-driven method, demonstrating that incorporating affective dimensions
significantly enhances the discriminative capacity across different engagement levels.
These hand-crafted representations rely on manually designed rules to extract
semantically meaningful patterns, successfully capturing cues closely associated with
studentengagement.However,thedesignoftheserulesheavilydependsonthedomain
knowledge and empirical expertise, limiting their adaptability to diverse and com-
plex educational scenarios. To construct more robust and generalized representations,
researchers also explore the potential of data-driven deep learning architectures, such
as CNN and Transformer.
2.1.2 CNN-Based Representations
Driven by the advancement of deep learning, methods based on CNN have emerged
as the mainstream for automated student engagement recognition. These methods
construct end-to-end architectures to extract visual cues including facial expressions,
headposturesandbodymovementsfromrawdata,therebyenablingtheclassification
of engagement states. Initial research established architectures from general image
and video understanding domains, highlighting the potential of deep learning in the
recognition of student engagement. For instance, [25] transferred the well-known I3D
modeltothestudentengagementrecognitiontaskandachievedhighrecognitionaccu-
racy. [26] used C3D to learn spatiotemporal features from video clips, improving the
accuracy of engagement recognition.
Recognizing the advantages of sequence modeling networks such as LSTM and
TCN in processing temporal dimension, some researchers focused on modeling the
temporal evolution of learning states by integrating spatial backbones with them. For
instance, [17] combined ResNet with attention-enhanced LSTM while [7] integrated
ResNet with TCN, to capture long-term dependency in behavioral sequences.
Inaddition,giventhedeploymentrequirementsofreal-worldeducationalpractices,
researchershaveexploredlightweightarchitecturestobalancecomputationalefficiency
and recognition accuracy. For instance, [27] enhanced ShuffleNetV2 with attention
mechanismtoensurecomputationalefficiency,while[28]integratedMobileNetV2with
LSTM,achievingacceptablerecognitionaccuracywithonly0.67Mparameters.These
studies collectively demonstrate the potential for real-time recognition of student
engagement in resource-constrained environments.
2.1.3 Transformer-Based Representations
The effectiveness of Transformer in computer vision introduces a novel technical
paradigm for student engagement recognition. Driven by the positional encoding and
self-attention mechanism, Transformer transcends the local reception limitations in
convolution networks, enabling the simultaneous modeling of diverse characteristics
across the long sequence, which captures the complex context in the learning process.
Building on these advantages, recent studies have applied Transformer to engage-
ment recognition. Early works focused on spatial features from facial images [29].
Recognizing the limitations of neglecting temporal dynamics, subsequent research
integrated temporal dimensions to enhance dynamic perception. For instance, [30]
5

captured dynamic behavioral variations via multi-scale temporal sampling, achieving
63.9% accuracy. [31] utilized a facial-guided masking strategy coupled with self-
supervised pretraining to prioritize discriminative features, further improving the
accuracy to 64.7%.
In summary, CNN-based and Transformer-based representation methods can
directly learn high-dimensional features from raw data. This avoids the time-
consuming process of manual feature engineering and provides strong spatiotemporal
generalization to adapt to complex classroom scenarios. However, these data-driven
methods may neglect critical prior knowledge such as affective states for accurate
engagement recognition if they lack dominant statistical weights in the training
data.Additionally,mostexistingstudentengagementrepresentationsfocusongeneral
spatiotemporal cues, leaving affective features insufficiently explored.
2.2 Imbalance Learning
Class imbalance has always been the challenging topic in computer vision (CV) and
natural language processing (NLP) [28]. In recent studies, two primary directions
have been extensively explored: data distribution rebalancing and cost-sensitive loss
reweighting.
Data distribution rebalancing achieves the balance by adjusting the sample pro-
portions of different classes within the training dataset, including oversampling,
undersamplingandtheSyntheticMinorityOversamplingTechnique(SMOTE).These
methods serve as the universal preprocessing step that is compatible with a wide
variety of algorithmic frameworks. In practice, oversampling and undersampling tech-
niques are frequently combined. While data-level resampling techniques such as
SMOTE combined with noise filtering [32], effectively balance distributions for tra-
ditional classifiers, they frequently cause severe minority-class overfitting in deep
neuralnetworks[18].Subsequentstudieshaveincreasinglyexploredcost-sensitiveloss
reweighting to mitigate decision bias without modifying the data distribution.
Cost-sensitive loss reweighting addresses the class imbalance by assigning higher
penalties for misclassification to the minority class within the loss function, which
allows the model to prioritize the minority class during training. [33] demonstrated
that the modification of the loss function could significantly improve the performance
on unbalanced datasets, providing empirical support for the effectiveness of cost-
sensitive learning. Extensive research has explored this direction, with representative
methods including Focal Loss for challenging samples [34], LDAM Loss for margin
adjustment[35],andClass-BalancedLossforfine-grainedbiascorrection[36].Despite
theireffectiveness,increasinglossweightsforminorityclassesmayinduceoptimization
instability, particularly in severe class imbalance scenarios [19]. Furthermore, early-
stage training with standard Empirical Risk Minimization (ERM) has been shown to
generate higher-quality representations compared to these reweighting strategies [35].
The aforementioned methods rely on the coupled training paradigm, where repre-
sentation learning and classification are optimized within a shared objective. Kang et
al.[20]demonstratedthatclassimbalanceprimarilyimpairsthediscriminativeweights
of classification, with negligible impact on representations learned by the backbone.
6

Motivated by this finding, they established a critical decoupled baseline by freez-
ing the backbone trained on the original distribution and retraining the classifier via
class-balanced sampling to recalibrate decision boundaries.
Inthecontextofstudentengagementrecognition,prevalentmethodsforaddressing
class imbalance rely on data distribution rebalancing or loss function reweighting. To
alleviate the negative impacts on minority class recognition, these methods typically
intervene in the optimization process, which is achieved by rebalancing the data dis-
tribution through oversampling and augmentation [16], or by applying cost-sensitive
loss reweighting such as Focal Loss [7] and weighted Cross-Entropy [17], to explicitly
guidethemodeltofocusonlow-engagementclasses.Thesemethodscoupleimbalance
adjustment with representation learning, which inevitably restricts the network from
acquiring unbiased representations.
3 Methodology
Fig.1 Theoverallarchitectureofdecoupledlearningforimbalancedstudentengagementrecognition.
To effectively recognize student engagement in imbalanced online learning envi-
ronments, this research investigates a decoupled learning method that integrates
spatiotemporal feature and affective feature. The overall architecture of our proposed
method is illustrated in Figure 1. The learning process is divided into two stages:
representationlearningandclassification.Inrepresentationlearning,themodelisstan-
dardly trained on the original data distribution using the instance-balanced sampling
and Cross-Entropy Loss. This stage focuses on optimizing the feature separability
of each engagement, ensuring the generalization of the subsequent classification. In
classification, the parameters of the trained backbone are frozen, and the classifier is
retrained via margin calibration to obtain balanced logits. Finally, these calibrated
logits are passed through Softmax to compute the confidence for each engagement.
7

3.1 Representation Learning
Video is utilized as input for its accessibility and informativeness in online learning
environments. The input video is sent to two different streams to extract spatiotem-
poral feature and affective feature. The overall architecture of representation learning
is illustrated in Figure 2.
Fig. 2 Theoverallarchitectureofdual-streamrepresentationlearningnetwork.
3.1.1 Spatiotemporal Feature Stream
Video Swin Transformer [37] is adopted as the backbone. Its shifted window atten-
tion mechanism enables cross-window interaction, capturing both global and local
features while maintaining linear computational complexity, thus contributing to the
applicability in real online environments.
For improving the adaptability of the model to both static and dynamic videos,
theBERTPretrainingofVideoTransformers(BEVT)[38]frameworkisintroducedto
provideVideoSwinTransformerwithinitializationweightsjointlypretrainedonlarge-
scale image and video datasets. This framework adopts a collaborative dual-stream
architecture: the image stream performs masked image modeling on ImageNet-1K
to focus on learning generalized spatial priors, while the video stream shares partial
network parameters and jointly optimizes the masked modeling of images and videos
on Kinetics-400.
WethenadaptthepretrainedVideoSwinTransformertoextracthigh-dimensional
features from videos. Specifically, the output of the last layer (stage 4) is taken as
the video representation. This output preserves the global and local spatiotemporal
information of the original video, thus providing a comprehensive understanding of
the students’ dynamic learning behaviors, which can be expressed as:
f
∈RT′×H′×W′×C
(1)
video
8

where T′, H′, and W′ denote the temporal step size and spatial dimensions after
| downsampling, | respectively, | and C represents | the channel | dimension. |     |
| ------------- | ------------- | ---------------- | ----------- | ---------- | --- |
Considering the high dimensionality of these features, average pooling across both
the temporal and spatial dimensions is subsequently utilized to obtain aggregated
| spatiotemporal | information | for downstream | classification: |     |     |
| -------------- | ----------- | -------------- | --------------- | --- | --- |
|                |             |                | T′ H′           | W′  |     |
1
|     | f spatiotemporal | =   | XXXf | video (t,h,w) | (2) |
| --- | ---------------- | --- | ---- | ------------- | --- |
T′×H′×W′
t=1h=1w=1
| 3.1.2 Affective | Feature | Stream |     |     |     |
| --------------- | ------- | ------ | --- | --- | --- |
Given the semantic redundancy among consecutive frames in video, processing all
frames compromises performance from high computational cost and the risk of hiding
emotional shifts critical to full affective modeling. We employ FFmpeg to extract key
framesbasedoninter-framesimilarity,aimingtoretainrepresentativefacialexpression
changes.
Fig. 3 The pretrained EmoFAN on AffectNet dataset is utilized to extract affective features from
videoframes.
As illustrated in Figure 3, the extracted key frames of video are then used as
the input to the Emotion Face Alignment Network (EmoFAN) [39], which integrates
face alignment and estimates both categorical and continuous emotions in a single
pass, making it suitable for accurate affective variations modeling on the basis of the
joint optimization of multiple correlated tasks. Pretrained on AffectNet [40], a large-
scaledatasetwithfine-grainedannotationsfordiscreteemotionclassesandcontinuous
affect dimensions (valence and arousal), this network enables the extraction of robust
affective features. We take the output of its last convolutional layer as the frame-level
affective features:
=Φ(f′),
|     | f   | affective,t | t∈{1,2,...,T} |     | (3) |
| --- | --- | ----------- | ------------- | --- | --- |
t
f′
where Φ(·) denotes the feature extraction of EmoFAN, represents the t-th input
t
| key frame, | and T is the | total number of | sampled key frames. |     |     |
| ---------- | ------------ | --------------- | ------------------- | --- | --- |
9

Theseframe-levelfeaturesarethensenttoaGRUtomodeltemporaldependencies
| across frames. |          | The hidden | state | update | at time     | step    | t is computed | as:      |     |
| -------------- | -------- | ---------- | ----- | ------ | ----------- | ------- | ------------- | -------- | --- |
|                |          |            | h     | =GRU(f |             | ,h      | )             |          | (4) |
|                |          |            |       | t      | affective,t |         | t−1           |          |     |
| We             | take the | hidden     | state | at the | last time   | step as | the affective | feature: |     |
|                |          |            |       | f      |             | =h      |               |          | (5) |
|                |          |            |       |        | affective   | T       |               |          |     |
| 3.1.3          | Feature  | Fusion     |       |        |             |         |               |          |     |
Spatiotemporal features capture broad engagement patterns from external behav-
ioraldynamics,whileaffectivefeaturesreflecttheunderstandingofinternalemotional
states. To retain the most learned information of different features, we concatenate
the spatiotemporal feature and affective feature to generate the final fused feature:
|     |     | f   | fusion =Concat(f |     | spatiotemporal |     | ,f affective | )   | (6) |
| --- | --- | --- | ---------------- | --- | -------------- | --- | ------------ | --- | --- |
The fused feature fully allows the classifier to learn the weights of different types
| of features, | thereby | better | guiding | the | classification |     | results. |     |     |
| ------------ | ------- | ------ | ------- | --- | -------------- | --- | -------- | --- | --- |
3.2 Classification
TheMarginCalibration(MARC)method[41]isutilizedtoadjusttheinitiallylearned
marginsafterstandardtraining,aimingtoobtainmorebalancedlogits.Tobeconcrete,
we retrain the classifier using the class-specific margin calibration model. For class i,
| the logit | output | by the | linear | classifier | can  | be expressed | as: |     |     |
| --------- | ------ | ------ | ------ | ---------- | ---- | ------------ | --- | --- | --- |
|           |        |        |        |            | η =W | z+b          |     |     |     |
|           |        |        |        |            | i i  | i            |     |     | (7) |
where W and b denote the weight and bias for class i, and z represents the features
|          | i      | i         |     |     |     |     |     |     |     |
| -------- | ------ | --------- | --- | --- | --- | --- | --- | --- | --- |
| from the | frozen | backbone. |     |     |     |     |     |     |     |
Geometrically,themarginisdefinedastheprojecteddistancefromasamplepoint
tothedecisionhyperplane,computedbyprojectingthefeaturevectorontothenormal
vector:
|           |         |     |         |     | W z+b | η   |     |     |     |
| --------- | ------- | --- | ------- | --- | ----- | --- | --- | --- | --- |
|           |         |     |         |     | i     | i i |     |     |     |
|           |         |     |         | d = |       | =   |     |     | (8) |
|           |         |     |         | i   | ∥W ∥  | ∥W  | ∥   |     |     |
|           |         |     |         |     | i     | i   |     |     |     |
| where ∥·∥ | denotes | the | L norm. |     |       |     |     |     |     |
2
The original margin is then linearly calibrated by introducing class-specific
| learnable | scaling | and | shifting | parameters: |           |        |     |     |     |
| --------- | ------- | --- | -------- | ----------- | --------- | ------ | --- | --- | --- |
|           |         |     |          | d           | i =ω i ·d | i +β i |     |     | (9) |
b
| The | calibrated | logits | are then | used | for final | classification: |       |     |      |
| --- | ---------- | ------ | -------- | ---- | --------- | --------------- | ----- | --- | ---- |
|     |            |        | η =∥W    | ∥d   | =ω        | ·η +β           | ·∥W ∥ |     | (10) |
|     |            |        | i        | i    | i i       | i i             | i     |     |      |
b
b
10

Thisclass-specificlearnablecalibrationallowsthemodeltoadaptivelyadjustdeci-
sionboundariesfordifferentlevelsof engagement,thusgeneratingmorebalancedand
| practical recognition |     | performance. |     |     |     |     |
| --------------------- | --- | ------------ | --- | --- | --- | --- |
| 4 Experiment          |     | Setting      |     |     |     |     |
4.1 Dataset
The real data in online learning is characterized by its unconstraint and complex-
ity, and student engagement recognition in practice is often challenged by diverse
factorsincludinglighting,background,andobstruction.Forthesimilaritytorealcon-
ditions,weevaluateourmethodontheDatasetforAffectiveStatesinE-Environments
| (DAiSEE) | [21]. |     |     |     |     |     |
| -------- | ----- | --- | --- | --- | --- | --- |
The dataset is designed for e-learning scenarios, capturing natural responses from
studentswatchingvariousvideostorecognizefouraffectivestates:boredom,confusion,
engagement, and frustration. Each state is annotated with four intensity levels: very
low, low, high, and very high. Our research focuses on recognizing the varying levels
| of student | engagement | within | online | learning environments. |     |     |
| ---------- | ---------- | ------ | ------ | ---------------------- | --- | --- |
Thedatasetconsistsof8,571validvideoclipscollectedfrom112universitystudents
(80 males and 32 females) aged between 18 and 30. During the data collection, the
students watched a combination of educational and entertaining videos for a total of
20 minutes, which was designed to induce natural transitions between focused and
| relaxed states, | thereby | revealing | dynamic | engagement | patterns. |     |
| --------------- | ------- | --------- | ------- | ---------- | --------- | --- |
640×480
| All videos | were | recorded | using | standard webcams | with a resolution | of  |
| ---------- | ---- | -------- | ----- | ---------------- | ----------------- | --- |
at 30 frames per second, which is close to the conditions used by general learners.
The recording scenarios cover typical learning environments, including dormitories,
laboratories, and libraries, under three different lighting conditions such as bright,
dark, and moderate. These characteristics allow this dataset to capture diversity in
both environmental conditions and internal states of students, effectively reflecting
| the complexity | of real | online | learning | processes. |     |     |
| -------------- | ------- | ------ | -------- | ---------- | --- | --- |
Figure 4 presents typical frame examples corresponding to different engagement
levelswithinthedataset.Itcanbeobservedthattherearesignificantvisualdifferences
in facial orientation, gaze focus, and body posture between the ”very low” and ”very
high”. However, inter-class ambiguity also exists such as the high visual similarity
between the ”high” and ”very high”, which increases the difficulty of fine-grained
recognition.
The data distribution is illustrated in Table 1. It is worth noting that the dataset
presents severe class imbalance, specifically the number of samples in ”very low” and
| ”low” is exceedingly |     | limited | compared | to other classes. |     |     |
| -------------------- | --- | ------- | -------- | ----------------- | --- | --- |
| 4.2 Implementation   |     | Details |          |                   |     |     |
In the spatiotemporal feature stream, we fine-tune the pretrained Video Swin Trans-
former on the DAiSEE dataset for 30 epochs. Limited by computational constraints,
the batch size is set to 4. We employ the Cross-Entropy loss function and utilize
AdamWastheoptimizer,withaninitiallearningrateof0.0001.Furthermore,aweight
11

Fig. 4 Representativeframesillustratingthefourlevelsofstudentengagement.
| Table | 1 Distributionofvideosacrossfourengagementlevels. |             |               |            |       |
| ----- | ------------------------------------------------- | ----------- | ------------- | ---------- | ----- |
|       | Engagement                                        | Trainingset | Validationset | Testingset | Total |
|       | Verylow                                           | 34          | 23            | 4          | 61    |
|       | Low                                               | 213         | 143           | 84         | 440   |
|       | High                                              | 2617        | 813           | 882        | 4312  |
|       | Veryhigh                                          | 2494        | 450           | 814        | 3758  |
|       | Total                                             | 5358        | 1429          | 1784       | 8571  |
decay of 0.002 is applied to mitigate overfitting. To enhance training stability in the
early stages, we implement a linear warmup strategy over the first 3 epochs. Follow-
ing this warmup phase, a cosine annealing schedule is adopted to smoothly decay the
| learning | rate as training | progresses. |     |     |     |
| -------- | ---------------- | ----------- | --- | --- | --- |
Intheaffectivefeaturestream,weutilizethepretrainedEmoFANtoextractframe-
levelaffectivefeatures.EmoFANusestheofficiallyprovidedpretrainedmodelwithits
defaultconfiguration.Theextractedfeaturesequencesarethentemporallyaggregated
usingatwo-layerGRUwithhiddendimensionof128.Topreventoverfitting,adropout
| layer | with a probability | of 0.2 is applied | as regularization. |     |     |
| ----- | ------------------ | ----------------- | ------------------ | --- | --- |
Following the fusion of these two streams, the hidden dimensions of classifier are
set to 256 and 64. We conduct the training process for 90 epochs using the AdamW
optimizer and a Cross-Entropy loss function, with the learning rate set to 0.001.
For the margin calibration in classification, Stochastic Gradient Descent (SGD)
is utilized as the optimizer, with a momentum of 0.9 and a weight decay of 0.001.
The initial learning rate is set to 0.005 with the cosine annealing schedule that grad-
ually decays it to 0 during the training process. To achieve optimal class balance, we
retrained the classifier for 20 epochs. All other configurations use default settings.
To ensure a fair comparison between different methods, we follow the evaluation
| setup | specified in the | work of these | compared methods. |     |     |
| ----- | ---------------- | ------------- | ----------------- | --- | --- |
12

| 5 Experimental      |     |     | Results        |     | and      | Analysis |     |
| ------------------- | --- | --- | -------------- | --- | -------- | -------- | --- |
| 5.1 Representation  |     |     | Learning       |     | Analysis |          |     |
| 5.1.1 Effectiveness |     |     | of Dual-Stream |     |          | Feature  |     |
Tovalidatetheeffectivenessoftheproposeddual-streamfeature,weconductcompara-
tiveexperimentswithexistingadvancedCNN-basedandTransformer-basedmethods,
as well as ablation studies on both spatiotemporal feature and affective feature. The
| results are | presented | in  | Table | 2.  |     |     |     |
| ----------- | --------- | --- | ----- | --- | --- | --- | --- |
Table 2 Performancecomparisonofdifferentmethods.
|     |     | Type |     |     |                | Method | Accuracy |
| --- | --- | ---- | --- | --- | -------------- | ------ | -------- |
|     |     |      |     |     | ResNet+TCN[7]  |        | 62.6%    |
|     |     |      |     |     | ResNet+LSTM[7] |        | 60.2%    |
CNN-based
|     |     |                   |     |     | EfficientNet+LSTM[8]  |           | 63.9% |
| --- | --- | ----------------- | --- | --- | --------------------- | --------- | ----- |
|     |     |                   |     |     | ShuffleNetv2[6]       |           | 61.2% |
|     |     |                   |     |     |                       | ViT[11]   | 55.9% |
|     |     | Transformer-based |     |     | EngageFormer[9]       |           | 63.9% |
|     |     |                   |     |     |                       | ViViT[10] | 63.9% |
|     |     |                   |     |     |                       | Swin-Im1K | 60.8% |
|     |     |                   |     |     | Spatiotemporalfeature |           | 65.0% |
Ours
|     |     |     |     |     | Affectivefeature   |     | 61.3% |
| --- | --- | --- | --- | --- | ------------------ | --- | ----- |
|     |     |     |     |     | Dual-streamfeature |     | 66.4% |
*Swin-Im1KreferstotheVideoSwinTransformerpretrainedonImageNet-
1K.
In comparative experiments, it can be observed that the proposed dual-stream
feature achieves the overall accuracy of 66.4%, consistently outperforming all CNN-
based and Transformer-based compared methods. Specifically, compared to the best
baselinemethodsuchasEfficientNet+LSTM,EngageFormer,andViViT,ourmethod
| realizes | significant | improvement |     | of  | 2.5%. |     |     |
| -------- | ----------- | ----------- | --- | --- | ----- | --- | --- |
ForCNN-basedmethods,architecturesthatcombinespatialfeatureextractorwith
temporal sequence network (e.g., ResNet+TCN and EfficientNet+LSTM) demon-
strate acceptable performance, peaking at 63.9%. Their performance bottleneck may
be attributed to the local reception limitations of convolution networks when mod-
eling the global context of the learning process, coupled with the lack of affective
| information | critical | for | fine-grained |     | engagement | understanding. |     |
| ----------- | -------- | --- | ------------ | --- | ---------- | -------------- | --- |
The results of Transformer-based methods highlight the critical role of temporal
dynamics.Specifically,theimage-basedarchitectureViTachievesthelowestaccuracy
of55.9%,revealingthattrainingsolelyonstaticframesmayseverelyrestrictaccuracy
13

in student engagement recognition. While Video Transformer such as EngageFormer
andViViTovercomethislimitationbyleveragingself-attentionmechanismstosimul-
taneouslymodelspatiotemporalcharacteristicsacrossthesequence—allowingthemto
reach 63.9%—they still rely solely on a general visual modality.
These results indicate that while advanced spatiotemporal modeling is essential,
depending on general visual behaviors neglects crucial affective information, which
restricts further improvements in complex education environments. Our proposed
method overcomes this limitation by systematically integrating general visual behav-
iors with explicit affective states, allowing the dual-stream architecture to construct a
more comprehensive representation of student engagement.
The ablation studies further validate the contributions of each feature. The spa-
tiotemporal feature stream reaches an accuracy of 65.0%, already surpassing all
baselinemethods.Itisalsoworthnotingthatitexhibitsanimprovementof4.2%over
the Swin-Im1K (60.8%), confirming that the image-video joint pretraining combined
with the Video Swin Transformer effectively captures robust temporal dynamics and
spatialvariations,ratherthanrelyingsolelyonstaticspatialpriors.Thefusionofboth
streamsgeneratesclearimprovementovertheindividualspatiotemporal(+1.4%)and
affective (+5.1%) feature streams. This synergistic enhancement demonstrates that
these two types of features are not redundant, but highly complementary.
5.1.2 Effectiveness of Sequence Aggregation
After extracting frame-level affective features via EmoFAN, an appropriate sequence
aggregation strategy is required to fuse these localized representations into a global
affective feature. This process is essential for effectively modeling the dynamic evolu-
tion of students’ psychological states throughout the online video. As shown in Table
3, the selection of aggregation strategy significantly impacts the final recognition per-
formance. The Gated Recurrent Unit (GRU) achieves the optimal accuracy of 66.4%,
generating improvements of 1.2%, 3.3%, and 4.0% over TCN, Attention pooling and
Average pooling.
Table 3 Performancecomparisonofdifferenttemporalaggregation
strategies.
Aggregationstrategy Accuracy
GRU 66.4%
TCN 65.2%
Averagepooling 62.4%
Attentionpooling 63.1%
The performance difference among these strategies highlights the critical impor-
tanceofsequentialdependencyinaffectivemodeling.Staticaggregationmethodssuch
14

asAveragepooling(62.4%)andAttentionpooling(63.1%),inevitablydiscardthetem-
poral order of emotional shifts, resulting in the loss of behavioral context. Although
TCN(65.2%)mitigatesthislimitationbycapturingtemporalpatternsthroughcausal
convolutions, it still falls short of GRU. The superiority of GRU may be attributed
to its recurrent architecture: unlike the fixed receptive fields of causal convolutions,
GRU dynamically updates its hidden states to model temporal dependencies across
frames, making it capable of encoding the continuous trajectory of affective states.
Thissequentialmemorymechanismensuresthemorecoherentaffectiverepresentation
for the final engagement classification.
5.1.3 Generalization on Different Engagement
The above experiments focus on changes in overall metrics. We know that not every
improvement in overall accuracy will translate into practical assistance in real-world
teaching, though it may reflect a more optimized model. In decision-sensitive tasks
such as student engagement recognition, teachers prioritize the reliable identification
of specific engagement states. For instance, when teachers rely on automated recog-
nition to dynamically adjust instructional strategies, accurately identifying highly
engaged student groups—enabling the timely introduction of in-depth pedagogical
content—holds more practical value than the overall accuracy metric. Conversely, the
accurate recognition of low engagement allows for immediate interventions to redirect
students’ attention.
Wefurtheranalyzethebalancebetweenprecisionandrecallacrossdifferentclasses.
Precision reflects the risk of false positives (FP), whereas recall indicates the risk of
falsenegatives(FN).Misclassifyingastudentaslowengagement(FP)canunnecessar-
ily disrupt the teaching rhythm and undermine the teacher’s trust in the automated
system,whilemisseddetections(FN)resultinlostopportunitiesfortimelypedagogical
intervention.
As shown in Table 4, the proposed dual-stream feature exhibits superior general-
izationacrossmostcategoriescomparedtoexistingbaselines.Forthemajorityclasses
(”High” and ”Very high”), our method maintains highly competitive and balanced
performance, achieving a precision of 65.8% and 67.8%, respectively. Crucially, in
the challenging ”Low” engagement class, the dual-stream feature achieves the highest
recall of 19.0% with a strong precision of 72.7%.
ForCNN-basedmethods,whilearchitecturessuchasEfficientNet+LSTMshowcer-
tain capability in recognizing this minority category, their recall consistently remains
below10%(peakingat9.5%).Thisindicatesthattheymissthemajorityofdistracted
students, rendering them less effective for real-time pedagogical intervention. Simi-
larly, Transformer-based methods exhibit limitations on the minority class. ViT and
ViViT entirely miss the ”Low” engagement class, and EngageFormer achieves only
9.5% recall, highlighting their vulnerability to scarce and imbalanced training data.
The analysis of individual feature streams validates the necessity of our dual-
stream design. Relying solely on the spatiotemporal feature generates high precision
(75.0%) for the ”Low” class but constrains the recall to 14.3%. Meanwhile, the affec-
tive feature stream captures some low-engagement instances but suffers from limited
precision (29.2%). By systematically fusing the two types of features, the dual-stream
15

Table 4 Class-wiseprecision(P)andrecall(R)comparisonofdifferentmethods.
Engagement
Type Method
|                | Verylow   | Low        | High              | Veryhigh |
| -------------- | --------- | ---------- | ----------------- | -------- |
|                | P R       | P R        | P R               | P R      |
| ResNet+TCN[7]  | 0.0% 0.0% | 43.8% 8.3% | 63.5% 67.6% 62.1% | 63.1%    |
| ResNet+LSTM[7] | 0.0% 0.0% | 50.0% 7.1% | 61.7% 61.1% 59.0% | 65.0%    |
CNN-based
| EfficientNet+LSTM[8] | 0.0% 0.0% | 57.1% 9.5% | 64.1% 68.8% 64.1% | 64.4% |
| -------------------- | --------- | ---------- | ----------------- | ----- |
| ShuffleNetv2[6]      | 0.0% 0.0% | 41.2% 8.3% | 61.4% 64.9% 61.6% | 62.9% |
| ViT[11]              | 0.0% 0.0% | 0.0% 0.0%  | 56.4% 60.3% 55.8% | 57.3% |
Transformer-based
| EngageFormer[9]       | 0.0% 0.0% | 57.1% 9.5%  | 62.6% 72.0% 65.7% | 61.1% |
| --------------------- | --------- | ----------- | ----------------- | ----- |
| ViViT[10]             | 0.0% 0.0% | 0.0% 0.0%   | 61.4% 75.2% 67.7% | 58.4% |
| Swin-Im1K             | 0.0% 0.0% | 30.0% 7.1%  | 61.9% 63.8% 60.5% | 63.4% |
| Spatiotemporalfeature | 0.0% 0.0% | 75.0% 14.3% | 63.9% 71.5% 66.4% | 63.4% |
Ours
| Affectivefeature   | 0.0% 0.0% | 29.2% 8.3%  | 61.8% 67.3% 61.7% | 60.4% |
| ------------------ | --------- | ----------- | ----------------- | ----- |
| Dual-streamfeature | 0.0% 0.0% | 72.7% 19.0% | 65.8% 73.7% 67.8% | 63.6% |
Fig. 5 Confusion matrices of engagement recognition using different feature representations: (a)
spatiotemporalfeature,(b)affectivefeature,and(c)thefuseddual-streamfeature.
architecture achieves a synergistic balance, improving the recall to optimal 19.0%
while maintaining robust precision of 72.7%. Additionally, compared to Swin-Im1K,
the spatiotemporal feature stream achieves significant improvements across almost
all classes, further substantiating the advantage of joint image-video pretraining in
capturing diverse video dynamics.
Tofurtheranalyzehowdifferenttypesoffeaturesinfluencethespecificerrordistri-
butionacrossengagementclasses,weutilizenormalizedconfusionmatricestovisualize
16

and compare three distinct features: the spatiotemporal feature, the affective feature,
and the dual-stream feature. The results are illustrated in Figure 5.
For ”Very low” engagement, both spatiotemporal feature and affective feature
completelymisclassifysamplesintothe”High”or”Veryhigh”engagement.Although
the fused dual-stream feature still fails to achieve correct recognition, it successfully
shifts a portion of these misclassified samples back to the semantically closer ”Low”
engagement. For ”Low” engagement, the dual-stream feature achieves higher recogni-
tion accuracy than either individual feature. This demonstrates that the dual-stream
featureeffectivelyenhancestheinter-classseparabilityamongclasseswithsubstantial
differences such as low versus high engagement.
Regardingthe”High”and”Veryhigh”engagement,thedual-streamfeaturesignif-
icantlyreducesclassificationerrorsbetweenthesevisuallyconfusableclassescompared
to using only the affective feature. This indicates that spatiotemporal dynamics pro-
vide effective supplementary information. Conversely, integrating the affective feature
also generates superior performance compared to relying solely on the spatiotemporal
feature.
The above results collectively demonstrate that the dual-stream architecture pro-
vides the high-quality representations necessary for mitigating decision bias in the
subsequent decoupled classification phase.
However,itcanbeobservedthatallevaluatedmethodsretain0%forbothprecision
andrecallinthe”Verylow”class.Wefocusonmargincalibrationindecoupledlearning
for class imbalance in the subsequent analysis.
5.2 Imbalanced Learning Analysis
5.2.1 Effectiveness of Margin Calibration in Decoupled Learning
ToevaluatetheeffectivenessoftheMarginCalibrationinDecoupledLearning(MCDL)
method for class imbalance, we compare it with two representative imbalanced learn-
ing methods: Class-Balanced Sampling (CBS) for data distribution rebalancing, and
Label-Distribution-Aware Margin (LDAM) loss for cost-sensitive loss reweighting.
The results of overall accuracy and macro F1-score are presented in Tables 5 and
6, respectively. MCDL consistently generates performance improvements across all
evaluatedarchitectures,includingtraditionalCNN-basedandTransformer-basedbase-
lines. This result indicates that while maintaining the original representation learning
capabilities, adjusting the decision boundaries enables the correct identification of
misclassified marginal samples. It also highlights the extensive applicability of MCDL
across diverse backbones. It is worth noting that when applied to the proposed dual-
stream feature, MCDL achieves the highest accuracy of 67.4% and macro F1-score
of 0.557, realizing further improvement of 1.0% and 0.144 over the standard coupled
training baseline (66.4% and 0.413). Additionally, the spatiotemporal feature stream
exhibits significant 1.8% and 0.087 improvement after MCDL.
RegardingtheperformanceofLDAM,itbenefitsTransformer-basedbackboneslike
ViT and Swin-Im1K by raising accuracy by 0.8% and 0.7%, and Macro F1-scores by
0.030 and 0.006, respectively. However, it performs unstably on CNN-based architec-
tures, resulting in performance declines for ResNet+LSTM and EfficientNet+LSTM.
17

Table5 Accuracyevaluationofdifferentimbalancelearningmethodsacrossvariousbackbones.
|                |          |       | Rebalanced  |        | Change |        |
| -------------- | -------- | ----- | ----------- | ------ | ------ | ------ |
| Method         | Baseline |       |             |        |        |        |
|                |          | MCDL  | CBS LDAM    | MCDL   | CBS    | LDAM   |
| ResNet+TCN[7]  | 62.6%    | 64.0% | 59.1% 63.1% | +1.4%↑ | -3.5%↓ | +0.5%↑ |
| ResNet+LSTM[7] | 60.2%    | 61.4% | 54.8% 59.1% | +1.2%↑ | -5.4%↓ | -1.1%↓ |
EfficientNet+LSTM[8] 63.9% 65.0% 59.8% 63.2% +1.1%↑ -4.1%↓ -0.7%↓
| ShuffleNetv2[6] | 61.2% | 62.1% | 57.9% 62.3% | +0.9%↑ | -3.3%↓ | +1.1%↑ |
| --------------- | ----- | ----- | ----------- | ------ | ------ | ------ |
| ViT[11]         | 55.9% | 56.1% | 53.1% 56.7% | +0.2%↑ | -2.8%↓ | +0.8%↑ |
| Swin-Im1K       | 60.8% | 62.3% | 54.3% 61.5% | +1.5%↑ | -6.5%↓ | +0.7%↑ |
Spatiotemporalfeature 65.0% 66.8% 59.6% 65.8% +1.8%↑ -5.4%↓ +0.8%↑
Dual-streamfeature 66.4% 67.4% 58.1% 64.8% +1.0%↑ -8.3%↓ -1.6%↓
Table 6 MacroF1-scoreevaluationofdifferentimbalancelearningmethodsacrossvarious
backbones.
|                |          |       | Rebalanced  |         | Change  |         |
| -------------- | -------- | ----- | ----------- | ------- | ------- | ------- |
| Method         | Baseline |       |             |         |         |         |
|                |          | MCDL  | CBS LDAM    | MCDL    | CBS     | LDAM    |
| ResNet+TCN[7]  | 0.355    | 0.421 | 0.323 0.420 | +0.066↑ | -0.032↓ | +0.065↑ |
| ResNet+LSTM[7] | 0.339    | 0.348 | 0.292 0.324 | +0.009↑ | -0.047↓ | -0.015↓ |
EfficientNet+LSTM[8] 0.367 0.436 0.332 0.346 +0.069↑ -0.035↓ -0.021↓
| ShuffleNetv2[6] | 0.348 | 0.366 | 0.303 0.366 | +0.018↑ | -0.045↓ | +0.018↑ |
| --------------- | ----- | ----- | ----------- | ------- | ------- | ------- |
| ViT[11]         | 0.287 | 0.304 | 0.272 0.317 | +0.017↑ | -0.015↓ | +0.030↑ |
| Swin-Im1K       | 0.342 | 0.419 | 0.289 0.348 | +0.077↑ | -0.053↓ | +0.006↑ |
Spatiotemporalfeature 0.391 0.478 0.341 0.399 +0.087↑ -0.050↓ +0.008↑
| Dual-streamfeature | 0.413 | 0.557 | 0.314 0.437 | +0.144↑ | -0.099↓ | +0.024↑ |
| ------------------ | ----- | ----- | ----------- | ------- | ------- | ------- |
Comparing ResNet+TCN with ResNet+LSTM, this is likely because LSTM is highly
sensitive to gradient scales during the optimization of temporal modeling. The gra-
dient amplification effect of LDAM on minority classes easily interferes with this
optimization stability, resulting in the lack of effective temporal features. This result
indicates that the LDAM loss has certain dependence on the backbone’s representa-
tion,presentinglimitationswhendealingwithclassimbalanceinlearningengagement
recognition.
Regarding the performance of CBS, the significant drop in accuracy and macro
F1-score are observed across all methods. This directly indicates that in complex
online video data, increasing the frequency of minority classes through resampling
18

does not construct more discriminative learning distribution. Instead, by introducing
temporally redundant and pose repetitive samples, it causes the model to overfit to
local visual patterns. This phenomenon aligns with the observation verified by [18].
5.2.2 Generalization on Different Engagement
As previously established in the baseline analysis, standard coupled training com-
pletely fails to recognize the minority ’Very low’ engagement class. We evaluate
the generalization performance of different imbalanced learning strategies across
engagement levels, as presented in Table 7.
The experimental results demonstrate that MCDL significantly outperforms CBS
andLDAMinoptimizingthemodel’sdiscriminativecapacityforminorityclasses.For
”Very low” engagement, the integration of MCDL with the dual-stream architecture
achieves the recall of 50.0% and precision of 40.0%, which is the best performance
among all evaluated configurations. While LDAM makes some progress by achieving
the recall of 25.0% and precision of 33.0% with ResNet+TCN, its recognition results
remain 0% on the majority of baseline methods, exhibiting significant instability.
Asimilartrendofimprovementisobservedin”low”engagement.Whenintegrated
with the dual-stream architecture, MCDL achieves the recall of 28.6% and precision
of 77.4%, showing a notable increase compared to the dual-stream baseline (19.0%
recall and 66.7% precision).
Fig. 6 Confusionmatricesofthedual-streamnetworkusingdifferentimbalancelearningmethods:
(a)baselinedual-streamfeature,(b)withMCDL,and(c)withLDAM.
To further conduct a fine-grained observation of the classification patterns, we
visualize the normalized confusion matrices in Figure 6. The core challenge of class
imbalanceliesinthemodel’stendencytopredictminorityclasssamplesasthemajor-
ityclass.ThestandardtrainingparadigmillustratedinFigure6(a)intuitivelyconfirms
this phenomenon: almost all ”Very low” engagement samples are misclassified as the
most populous ”High” engagement, despite the substantial distinction between them
in both behavioral manifestations and affective states. Similarly, for ”Low” engage-
ment, a large portion of samples is erroneously classified into the ”High” and ”Very
high” classes.
19

Table 7 ComprehensivePrecision(P)andRecall(R)evaluationofbaselinesacrossdifferent
imbalancelearningmethods.
Engagement
Strategy Method
|                      | Verylow   | Low        | High        | Veryhigh    |
| -------------------- | --------- | ---------- | ----------- | ----------- |
|                      | P R       | P R        | P R         | P R         |
| ResNet+TCN[7]        | 0.0% 0.0% | 43.8% 8.3% | 63.5% 67.6% | 62.1% 63.1% |
| ResNet+LSTM[7]       | 0.0% 0.0% | 50.0% 7.1% | 61.7% 61.1% | 59.0% 65.0% |
| EfficientNet+LSTM[8] | 0.0% 0.0% | 57.1% 9.5% | 64.1% 68.8% | 64.1% 64.4% |
| ShuffleNetv2[6]      | 0.0% 0.0% | 41.2% 8.3% | 61.4% 64.9% | 61.6% 62.9% |
Baseline
| ViT[11]               | 0.0% 0.0%   | 0.0% 0.0%   | 56.4% 60.3% | 55.8% 57.3% |
| --------------------- | ----------- | ----------- | ----------- | ----------- |
| Swin-Im1K             | 0.0% 0.0%   | 30.0% 7.1%  | 61.9% 63.8% | 60.5% 63.4% |
| Spatiotemporalfeature | 0.0% 0.0%   | 75.0% 14.3% | 63.9% 71.5% | 66.4% 63.4% |
| Dual-streamfeature    | 0.0% 0.0%   | 72.7% 19.0% | 65.8% 73.7% | 67.8% 63.6% |
| ResNet+TCN[7]         | 16.7% 25.0% | 45.0% 10.7% | 66.4% 65.6% | 62.5% 68.1% |
| ResNet+LSTM[7]        | 0.0% 0.0%   | 33.3% 8.3%  | 64.1% 59.6% | 59.8% 69.2% |
| EfficientNet+LSTM[8]  | 16.7% 25.0% | 64.7% 13.1% | 66.3% 66.7% | 64.0% 68.7% |
| ShuffleNetv2[6]       | 0.0% 0.0%   | 45.5% 11.9% | 63.3% 63.6% | 61.9% 66.0% |
MCDL
| ViT[11]               | 0.0% 0.0%   | 33.3% 3.6%  | 57.1% 58.5% | 55.5% 59.2% |
| --------------------- | ----------- | ----------- | ----------- | ----------- |
| Swin-Im1K             | 20.0% 25.0% | 26.2% 13.1% | 66.5% 58.6% | 60.8% 71.6% |
| Spatiotemporalfeature | 12.5% 25.0% | 75.9% 26.2% | 67.5% 69.4% | 66.3% 68.4% |
| Dual-streamfeature    | 40.0% 50.0% | 77.4% 28.6% | 67.1% 70.9% | 67.4% 67.7% |
| ResNet+TCN[7]         | 0.0% 0.0%   | 22.2% 4.8%  | 60.5% 64.2% | 58.6% 59.6% |
| ResNet+LSTM[7]        | 0.0% 0.0%   | 14.3% 2.4%  | 56.3% 56.6% | 54.1% 58.6% |
| EfficientNet+LSTM[8]  | 0.0% 0.0%   | 33.3% 6.0%  | 60.4% 64.3% | 60.0% 60.7% |
| ShuffleNetv2[6]       | 0.0% 0.0%   | 6.7% 1.2%   | 59.2% 60.7% | 57.5% 61.1% |
CBS
| ViT[11]               | 0.0% 0.0%   | 0.0% 0.0%  | 53.8% 57.1% | 52.7% 54.4% |
| --------------------- | ----------- | ---------- | ----------- | ----------- |
| Swin-Im1K             | 0.0% 0.0%   | 9.5% 2.4%  | 55.7% 56.7% | 53.9% 57.2% |
| Spatiotemporalfeature | 0.0% 0.0%   | 58.3% 8.3% | 59.4% 66.1% | 60.4% 58.2% |
| Dual-streamfeature    | 0.0% 0.0%   | 27.3% 3.6% | 58.8% 60.4% | 57.9% 61.5% |
| ResNet+TCN[7]         | 33.0% 25.0% | 33.0% 6.0% | 64.3% 67.8% | 62.3% 64.0% |
| ResNet+LSTM[7]        | 0.0% 0.0%   | 33.0% 4.8% | 60.8% 60.5% | 58.0% 63.5% |
| EfficientNet+LSTM[8]  | 0.0% 0.0%   | 40.0% 4.8% | 63.4% 69.2% | 63.8% 63.1% |
| ShuffleNetv2[6]       | 0.0% 0.0%   | 33.0% 3.6% | 62.6% 66.3% | 62.3% 64.3% |
LDAM
| ViT[11]               | 0.0% 0.0%   | 45.5% 6.0%  | 57.5% 60.3% | 56.1% 58.4% |
| --------------------- | ----------- | ----------- | ----------- | ----------- |
| Swin-Im1K             | 0.0% 0.0%   | 30.4% 8.3%  | 62.8% 64.6% | 61.1% 63.9% |
| Spatiotemporalfeature | 0.0% 0.0%   | 68.4% 15.5% | 65.6% 71.0% | 66.5% 65.6% |
| Dual-streamfeature    | 16.7% 25.0% | 54.5% 14.3% | 64.3% 72.8% | 66.2% 61.5% |
Beyondthechallengeofclassimbalance,thehighvisualsimilaritybetween”High”
and ”Very high” engagement introduces additional difficulties for fine-grained stu-
dent engagement recognition. While the utilization of both MCDL and LDAM
achievesimprovementsinrecognizing”Verylow”engagement,LDAMintroducesmore
errors across other engagement classes compared to standard training. Specifically,
it increases the confusion between ”High” and ”Very high” engagement during the
imbalancelearningprocess.Incontrast,whilemaintainingtheoverallmisclassification
20

ratebetweenthesetwomajorityclassescomparabletothebaseline,MCDLsimultane-
ously reclassifies a portion of the minority samples that were previously misclassified
intothe’High’and’Veryhigh’categories,provingtheeffectivetargetedcalibrationof
classification boundaries.
The above results collectively demonstrate that the decoupled learning framework
successfully mitigates the class imbalance of the DAiSEE dataset. By freezing the
robust spatiotemporal and affective features and focusing optimization solely on the
classificationboundary,MCDLensuresthatthemodelprovidesreliablerecognitionof
disengagedstudentswithoutcompromisingitsabilitytorecognizethebroaderpatterns
ofengagedstudents.Thisbalanceiscriticalforthepracticaldeploymentofengagement
recognition systems in real-world online learning scenarios.
6 Limitations and Future Work
Despitethepromisingresultsachievedbyourmethod,severallimitationsremainthat
point to directions for future research.
Confined to single-individual video data, the exploration of engagement repre-
sentation is limited. This research integrates spatiotemporal and affective cues from
video data, focusing on the individual level and does not fully account for the rich
variety of interaction signals available in online education. Student engagement is a
multi-dimensional construct that encompasses behavioral, emotional, and cognitive
dimensions. Relying solely on individual video data may overlook the interpersonal
factors in the learning process. Future research could investigate the integration of
complementarymodalities,suchasbackchannelfeedback,audiodialogues,andtextual
interaction logs, to establish more comprehensive assessments of engagement across
diverse learning contexts.
Theinterpretabilityoftheproposedrecognitionframeworkislimited.Thisresearch
relies on deep learning architectures, focusing on the extraction of high-dimensional
spatiotemporal and affective feature representations. This design does not provide
explanations for its classification decisions, which is required for building trust and
guiding actionable pedagogical interventions. Providing only engagement levels may
restrict educators from understanding the specific behavioral or emotional triggers
underlying students’ disengaged state. Future research could investigate the integra-
tion of Explainable Artificial Intelligence (XAI) techniques such as spatiotemporal
attention visualization or feature attribution methods, to establish more transparent
system for educational practice.
Finally, the exploration of efficient representation learning paradigms remains a
criticalfrontier.Whilethecurrentresearchreliesonrobustbutcomputationallyinten-
sive architectures such as Video Swin Transformer and EmoFAN to maximize feature
quality, balancing this discriminative capacity with algorithmic efficiency is essential
for scaling up multi-modal learning. Future work could investigate model compres-
sion strategies or lightweight backbones to optimize computational efficiency without
significantly compromising the recognition performance.
21

7 Conclusion
Inthisresearch,weaddresstwocriticalchallengesinonlinestudentengagementrecog-
nition: class imbalance and insufficient exploitation of affective cues. We propose a
novel decoupled learning method featuring a dual-stream architecture that effectively
synergizes spatiotemporal features with affective features. By decoupling represen-
tation learning from classification, our method allows the dual-stream backbone to
extract comprehensive and unbiased features from the imbalanced data distribution.
The implementation of margin calibration in classification adaptively adjusts the
decision boundaries, effectively mitigating the decision bias towards majority classes.
Extensiveexperimentsconducteddemonstratetheeffectivenessandgeneralization
of our proposed method. It achieves superior overall accuracy while simultaneously
improving the recognition capabilities for challenging minority classes, encourag-
ing future work to extend the decoupled learning paradigm to incorporate broader
multimodal representations that further enhance imbalanced student engagement
recognition.
Declarations
Funding
This research was supported in part by the Philosophy and Social Science Planning
Project of Guangdong Province under Grant GD26YJY41.
Availability of Data and Materials
The dataset analyzed during the current research is available in
the Indian Institute of Technology Hyderabad (IITH) repository,
https://people.iith.ac.in/vineethnb/resources/daisee.
Competing Interests
Allauthorsdeclarethattheyhavenocompetinginterests.Noneoftheauthorsofthis
researchisregisteredtotheeditorialsystemasaneditororreviewer,norisanyauthor
included in the editorial board members of the journal.
Authors’ Contributions
Wenhao Liao: design of the study, implementation of experiments and result anal-
ysis. Yuanyuan Wang: development of the study, critical review and revision of the
manuscript. Xinwei Zhai: data processing, assisting in the implementation of feature
extraction. Sineng Yan: data processing, assisting in the literature review. Eugene
Yujun Fu: development of the study, critical review and revision of the manuscript.
Acknowledgements
Not applicable.
22

| Ethics | Approval |     |     |     |     |     |     |
| ------ | -------- | --- | --- | --- | --- | --- | --- |
Not applicable.
| Consent | for | Participation |     | and Publication |     |     |     |
| ------- | --- | ------------- | --- | --------------- | --- | --- | --- |
Not applicable.
References
[1] Fredricks, J.A., Blumenfeld, P.C., Paris, A.H.: School engagement: Potential of
the concept, state of the evidence. Review of educational research 74(1), 59–109
(2004)
[2] Qarbal, I., Sael, N., Ouahabi, S.: Student’s engagement detection based on
| computer |     | vision: A systematic |     | literature | review. | IEEE | Access (2025) |
| -------- | --- | -------------------- | --- | ---------- | ------- | ---- | ------------- |
[3] Alshammari, S.H., Alrehaili, T.A.: The effect of teaching, social, and cognitive
presenceonstudentengagementinonlinecourses:astructuralequationmodelling
258,
| approach. |     | Acta Psychologica |     | 105183 | (2025) |     |     |
| --------- | --- | ----------------- | --- | ------ | ------ | --- | --- |
[4] Gupta, S., Kumar, P., Tekchandani, R.: A multimodal facial cues based engage-
ment detection system in e-learning context using deep learning approach.
| Multimedia |     | Tools and | Applications | 82(18), |     | 28589–28615 | (2023) |
| ---------- | --- | --------- | ------------ | ------- | --- | ----------- | ------ |
[5] Gopal, V.P.H.: Ai-based student engagement detection: Leveraging convolution
neuralnetworkmodelsforclassroomanalytics.InternationalJournalofIntelligent
| Systems |     | and Applications | in  | Engineering | 12(4), | 5077–5086 | (2024) |
| ------- | --- | ---------------- | --- | ----------- | ------ | --------- | ------ |
[6] Hu, Y., Jiang, Z., Zhu, K.: An optimized cnn model for engagement recognition
| in an | e-learning | environment. |     | Applied | Sciences | 12(16), | 8007 (2022) |
| ----- | ---------- | ------------ | --- | ------- | -------- | ------- | ----------- |
[7] Abedi,A.,Khan,S.S.:Improvingstate-of-the-artindetectingstudentengagement
with resnet and tcn hybrid network. In: 2021 18th Conference on Robots and
| Vision | (CRV), | pp. 151–157 | (2021). | IEEE |     |     |     |
| ------ | ------ | ----------- | ------- | ---- | --- | --- | --- |
[8] Selim, T., Elkabani, I., Abdou, M.A.: Students engagement level detection in
onlinee-learningusinghybridefficientnetb7togetherwithtcn,lstm,andbi-lstm.
| Ieee | Access | 10, 99573–99583 |     | (2022) |     |     |     |
| ---- | ------ | --------------- | --- | ------ | --- | --- | --- |
[9] Mandia,S.,Singh,K.,Mitharwal,R.,Mushtaq,F.,Janu,D.:Transformer-driven
modeling of variable frequency features for classifying student engagement in
| online | learning. | arXiv | preprint | arXiv:2502.10813 |     | (2025) |     |
| ------ | --------- | ----- | -------- | ---------------- | --- | ------ | --- |
[10] Guo, Z., Zhou, Z., Pan, J., Liang, Y.: Engagement recognition in online learn-
ing based on an improved video vision transformer. In: 2023 International Joint
| Conference |     | on Neural | Networks | (IJCNN), | pp. | 1–8 (2023). | IEEE |
| ---------- | --- | --------- | -------- | -------- | --- | ----------- | ---- |
23

[11] Mandia, S., Singh, K., Mitharwal, R.: Vision transformer for automatic student
engagement estimation. In: 2022 IEEE 5th International Conference on Image
Processing Applications and Systems (IPAS), pp. 1–6 (2022). IEEE
[12] Pekrun, R.: The control-value theory of achievement emotions: Assumptions,
corollaries, and implications for educational research and practice. Educational
psychology review 18(4), 315–341 (2006)
[13] Baker, R.S., D’Mello, S.K., Rodrigo, M.M.T., Graesser, A.C.: Better to be
frustrated than bored: The incidence, persistence, and impact of learners’
cognitive–affectivestatesduringinteractionswiththreedifferentcomputer-based
learningenvironments.InternationalJournalofHuman-ComputerStudies68(4),
223–241 (2010)
[14] Santoni, M.M., Basaruddin, T., Junus, K.: Convolutional neural network model
basedstudents’engagementdetectioninimbalanceddaiseedataset.International
Journal of Advanced Computer Science and Applications 14(3), 617–626 (2023)
[15] Mandia, S., Singh, K., Mitharwal, R.: Deep learning-based student engagement
classificationinonlinelearning.InternationalJournalofPatternRecognitionand
Artificial Intelligence 38(15), 2452026 (2024)
[16] Kaur, A., Mustafa, A., Mehta, L., Dhall, A.: Prediction and localization of stu-
dent engagement in the wild. In: 2018 Digital Image Computing: Techniques and
Applications (DICTA), pp. 1–8 (2018). IEEE
[17] Liao, J., Liang, Y., Pan, J.: Deep facial spatiotemporal network for engagement
prediction in online learning. Applied Intelligence 51(10), 6609–6621 (2021)
[18] Cui, Y., Jia, M., Lin, T.-Y., Song, Y., Belongie, S.: Class-balanced loss based on
effective number of samples. In: Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, pp. 9268–9277 (2019)
[19] Huang, C., Li, Y., Loy, C.C., Tang, X.: Learning deep representation for imbal-
ancedclassification.In:ProceedingsoftheIEEEConferenceonComputerVision
and Pattern Recognition, pp. 5375–5384 (2016)
[20] Kang, B., Xie, S., Rohrbach, M., Yan, Z., Gordo, A., Feng, J., Kalantidis, Y.:
Decouplingrepresentationandclassifierforlong-tailedrecognition.arXivpreprint
arXiv:1910.09217 (2019)
[21] Gupta, A., D’Cunha, A., Awasthi, K., Balasubramanian, V.: Daisee: Towards
userengagementrecognitioninthewild.arXivpreprintarXiv:1609.01885(2016)
[22] Whitehill, J., Serpell, Z., Lin, Y.-C., Foster, A., Movellan, J.R.: The faces of
engagement:Automaticrecognitionofstudentengagementfromfacialexpressions.
IEEE Transactions on Affective Computing 5(1), 86–98 (2014)
24

[23] Niu, X., Han, H., Zeng, J., Sun, X., Shan, S., Huang, Y., Yang, S., Chen, X.:
Automatic engagement prediction with gap feature. In: Proceedings of the 20th
ACM International Conference on Multimodal Interaction, pp. 599–603 (2018)
[24] Abedi,A.,Khan,S.S.:Affect-drivenordinalengagementmeasurementfromvideo.
| Multimedia | Tools | and Applications |     | 83(8), 24899–24918 |     | (2024) |     |
| ---------- | ----- | ---------------- | --- | ------------------ | --- | ------ | --- |
[25] Zhang, H., Xiao, X., Huang, T., Liu, S., Xia, Y., Li, J.: An novel end-to-end
network for automatic student engagement recognition. In: 2019 IEEE 9th Inter-
national Conference on Electronics Information and Emergency Communication
| (ICEIEC), | pp. 342–345 |     | (2019). | IEEE |     |     |     |
| --------- | ----------- | --- | ------- | ---- | --- | --- | --- |
[26] Geng, L., Xu, M., Wei, Z., Zhou, X.: Learning deep spatiotemporal feature for
engagement recognition of online courses. In: 2019 IEEE Symposium Series on
| Computational | Intelligence |     | (SSCI), | pp. 442–447 | (2019). | IEEE |     |
| ------------- | ------------ | --- | ------- | ----------- | ------- | ---- | --- |
[27] Hu, Y., Jiang, Z., Zhu, K.: An optimized cnn model for engagement recognition
| in an e-learning |     | environment. | Applied | Sciences | 12(16), | 8007 | (2022) |
| ---------------- | --- | ------------ | ------- | -------- | ------- | ---- | ------ |
[28] Hoang, L., Shorten, G., O’Sullivan, B., Nguyen, H.D.: A lightweight and reliable
frameworktowardreal-timestudentengagementpredictionsinlearninganalytics
(2024)
[29] Mandia, S., Singh, K., Mitharwal, R.: Vision transformer for automatic student
engagement estimation. In: 2022 IEEE 5th International Conference on Image
| Processing | Applications |     | and Systems | (IPAS), | pp. | 1–6 (2022). | IEEE |
| ---------- | ------------ | --- | ----------- | ------- | --- | ----------- | ---- |
[30] Mandia,S.,Singh,K.,Mitharwal,R.,Mushtaq,F.,Janu,D.:Transformer-driven
modeling of variable frequency features for classifying student engagement in
| online learning. |     | arXiv preprint |     | arXiv:2502.10813 |     | (2025) |     |
| ---------------- | --- | -------------- | --- | ---------------- | --- | ------ | --- |
[31] Zhang, W.-L., Jia, R.-S., Wang, H., Che, C.-Y., Sun, H.-M.: A self-supervised
learning network for student engagement recognition from facial expressions.
IEEE Transactions on Circuits and Systems for Video Technology 34(12),
| 12399–12410 | (2024) |     |     |     |     |     |     |
| ----------- | ------ | --- | --- | --- | --- | --- | --- |
[32] Batista,G.E.,Prati,R.C.,Monard,M.C.:Astudyofthebehaviorofseveralmeth-
ods for balancing machine learning training data. ACM SIGKDD explorations
| newsletter | 6(1), | 20–29 (2004) |     |     |     |     |     |
| ---------- | ----- | ------------ | --- | --- | --- | --- | --- |
[33] Wang, S., Liu, W., Wu, J., Cao, L., Meng, Q., Kennedy, P.J.: Training deep
neuralnetworksonimbalanceddatasets.In:2016InternationalJointConference
| on Neural | Networks | (IJCNN), |     | pp. 4368–4374 | (2016). | IEEE |     |
| --------- | -------- | -------- | --- | ------------- | ------- | ---- | --- |
[34] Lin, T.-Y., Goyal, P., Girshick, R., He, K., Doll´ar, P.: Focal loss for dense object
detection. In: Proceedings of the IEEE International Conference on Computer
| Vision, | pp. 2980–2988 | (2017) |     |     |     |     |     |
| ------- | ------------- | ------ | --- | --- | --- | --- | --- |
25

[35] Cao,K.,Wei,C.,Gaidon,A.,Arechiga,N.,Ma,T.:Learningimbalanceddatasets
with label-distribution-aware margin loss. Advances in neural information pro-
| cessing systems | 32 (2019) |     |     |     |
| --------------- | --------- | --- | --- | --- |
[36] Cui, Y., Jia, M., Lin, T.-Y., Song, Y., Belongie, S.: Class-balanced loss based on
effective number of samples. In: Proceedings of the IEEE/CVF Conference on
| Computer Vision | and Pattern | Recognition, | pp. 9268–9277 | (2019) |
| --------------- | ----------- | ------------ | ------------- | ------ |
[37] Liu, Z., Ning, J., Cao, Y., Wei, Y., Zhang, Z., Lin, S., Hu, H.: Video swin trans-
former. In: Proceedings of the IEEE/CVF Conference on Computer Vision and
| Pattern Recognition, | pp. 3202–3211 | (2022) |     |     |
| -------------------- | ------------- | ------ | --- | --- |
[38] Wang, R., Chen, D., Wu, Z., Chen, Y., Dai, X., Liu, M., Jiang, Y.-G., Zhou,
L., Yuan, L.: Bevt: Bert pretraining of video transformers. In: Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp.
| 14733–14743 | (2022) |     |     |     |
| ----------- | ------ | --- | --- | --- |
[39] Toisoul, A., Kossaifi, J., Bulat, A., Tzimiropoulos, G., Pantic, M.: Estimation of
continuousvalenceandarousallevelsfromfacesinnaturalisticconditions.Nature
| Machine Intelligence | 3(1), | 42–50 (2021) |     |     |
| -------------------- | ----- | ------------ | --- | --- |
[40] Mollahosseini, A., Hasani, B., Mahoor, M.H.: Affectnet: A database for facial
expression, valence, and arousal computing in the wild. IEEE transactions on
| affective computing | 10(1), | 18–31 (2017) |     |     |
| ------------------- | ------ | ------------ | --- | --- |
[41] Wang, Y., Zhang, B., Hou, W., Wu, Z., Wang, J., Shinozaki, T.: Margin calibra-
tionforlong-tailedvisualrecognition.In:AsianConferenceonMachineLearning,
| pp. 1101–1116 | (2023). PMLR |     |     |     |
| ------------- | ------------ | --- | --- | --- |
26