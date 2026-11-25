2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)
|     |     | EMOE: |     | Modality-Specific |     |     | Enhanced |     | Dynamic |     | Emotion |     | Experts |     |
| --- | --- | ----- | --- | ----------------- | --- | --- | -------- | --- | ------- | --- | ------- | --- | ------- | --- |
53310.5202.43725RPVC/9011.01 :IOD | EEEI 5202© 00.13$/52/8-4634-5133-8-979 | )RPVC( noitingoceR nrettaP dna noisiV retupmoC no ecnerefnoC FVC/EEEI 5202
|     |     | YiyangFang*, |     |     | WenkeHuang*, |     | GuanchengWan*, |     |     | KehuaSu†, | MangYe† |     |     |     |
| --- | --- | ------------ | --- | --- | ------------ | --- | -------------- | --- | --- | --------- | ------- | --- | --- | --- |
NationalEngineeringResearchCenterforMultimediaSoftware,
SchoolofComputerScience,WuhanUniversity.
|     |     |     |     | {fangyiyang, |     |     | wenkehuang, | yemang}@whu.edu.cn |     |     |     |     |     |     |
| --- | --- | --- | --- | ------------ | --- | --- | ----------- | ------------------ | --- | --- | --- | --- | --- | --- |
https://github.com/fuyyyyy/EMOE
Abstract
This movie is
|     |     |     |     |     |     |     |     |     | Language |             |     |          | I’m fine | …   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | -------- | ----------- | --- | -------- | -------- | --- |
|     |     |     |     |     |     |     |     |     |          | absolutely  |     | Language |          |     |
amazing!
| Multimodal | Emotion |     | Recognition |     | (MER) aims | to  | predict |     |     |     |     |     |     |     |
| ---------- | ------- | --- | ----------- | --- | ---------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- |
…
humanemotionsbyleveragingmultiplemodalities,suchas Vision Vision
| vision, acoustics, |     | and | language. | However, |     | due to | the het- |     |     |     |     |     |     |     |
| ------------------ | --- | --- | --------- | -------- | --- | ------ | -------- | --- | --- | --- | --- | --- | --- | --- |
erogeneity of these modalities, MER faces two key chal- Acoustic Acoustic …
| lenges: | modality | balance |     | dilemma | and modality |     | special- |     |     |     |     |     |     |     |
| ------- | -------- | ------- | --- | ------- | ------------ | --- | -------- | --- | --- | --- | --- | --- | --- | --- |
ization disappearance. Existing methods often overlook ecnatropmI ecnatropmI
…
| the varying | importance   |     | of      | modalities | across    | samples | in    |     |     |          |     |          |     |     |
| ----------- | ------------ | --- | ------- | ---------- | --------- | ------- | ----- | --- | --- | -------- | --- | -------- | --- | --- |
| tackling    | the modality |     | balance | dilemma.   | Moreover, |         | main- |     |     |          |     |          |     |     |
|             |              |     |         |            |           |         |       |     |     | Modality |     | Modality |     |     |
stream decoupling methods, while preserving modality- (a) Modality Importance Examples
specificinformation,oftenneglectthepredictivecapability
unimodal
| of unimodal              | data. | To  | address  | these, | we propose |         | a novel |     |     |     |     |     |     |     |
| ------------------------ | ----- | --- | -------- | ------ | ---------- | ------- | ------- | --- | --- | --- | --- | --- | --- | --- |
| model, Modality-Specific |       |     | Enhanced |        | Dynamic    | Emotion | Ex-     |     |     |     |     |     |     |     |
perts (EMOE), consisting of: (1) Mixture of Modality Ex- Fusion multimodal
Network
pertsfordynamicallyadjustingmodalityimportancebased
| on sample | features, |     | and (2) | Unimodal | Distillation |     | to re- |     |     |     |     |     |     |     |
| --------- | --------- | --- | ------- | -------- | ------------ | --- | ------ | --- | --- | --- | --- | --- | --- | --- |
tainsingle-modalitypredictiveabilitywithinfusedfeatures.
EMOEenablesadaptivefusionbylearningauniquemodal-
(b) Multimodal Fusion Process
| ity weight | distribution |     | for | each sample, | enhancing |     | multi- |     |     |     |     |     |     |     |
| ---------- | ------------ | --- | --- | ------------ | --------- | --- | ------ | --- | --- | --- | --- | --- | --- | --- |
Figure1.Illustrationofmodalityimportanceexamplesandmulti-
| modal predictions |     | with | single-modality |     | predictions |     | to bal- |     |     |     |     |     |     |     |
| ----------------- | --- | ---- | --------------- | --- | ----------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- |
modalfusionprocessinMER.(a)illustratesaphenomenonwhere
| ance invariant |     | and | specific | features | in emotion |     | recogni- |     |     |     |     |     |     |     |
| -------------- | --- | --- | -------- | -------- | ---------- | --- | -------- | --- | --- | --- | --- | --- | --- | --- |
themodalitycontentindifferentsamplesaffectsthevaryingim-
tion.Experimentalresultsonbenchmarkdatasetsshowthat
|                          |          |          |                             |            |             |     |     | portanceofeachmodalityduringfusion.                    |             |         |           |            | (Inthispaper, | sample |
| ------------------------ | -------- | -------- | --------------------------- | ---------- | ----------- | --- | --- | ------------------------------------------------------ | ----------- | ------- | --------- | ---------- | ------------- | ------ |
| EMOE                     | achieves | superior | or                          | comparable | performance |     | to  |                                                        |             |         |           |            |               |        |
|                          |          |          |                             |            |             |     |     | referstotheinputsfromallmodalitiesforasingleinstance.) |             |         |           |            |               | (b)    |
| state-of-the-artmethods. |          |          | Additionally,weextendEMOEto |            |             |     |     |                                                        |             |         |           |            |               |        |
|                          |          |          |                             |            |             |     |     | shows                                                  | that during | fusion, | the model | emphasizes | multimodal    | in-    |
Multimodal Intent Recognition (MIR), further demonstrat- variantfeatureswhiledisregardingunimodalability.
ingitseffectivenessandversatility.
|     |     |     |     |     |     |     |     | formation | [54],      | which | can enhance          | the | prediction | of emo-  |
| --- | --- | --- | --- | --- | --- | --- | --- | --------- | ---------- | ----- | -------------------- | --- | ---------- | -------- |
|     |     |     |     |     |     |     |     | tional    | behaviors. |       | With the development |     | of deep    | learning |
1.Introduction
[1,19,20,59],MERhasemergedasarapidlyexpandingre-
searchfieldinaffectivecomputing[40],offeringnumerous
| Multimodal | Emotion |     | Recognition | (MER) | is  | a critical | task |               |     |                                     |     |     |     |         |
| ---------- | ------- | --- | ----------- | ----- | --- | ---------- | ---- | ------------- | --- | ----------------------------------- | --- | --- | --- | ------- |
|            |         |     |             |       |     |            |      | applications, |     | likeintelligenttutoringsystems[38], |     |     |     | product |
inaffectivecomputingthataimstopredicthumanemotions
feedbackassessment[33],androbotics[31].
| by leveraging |     | multiple  | data     | modalities, | including   |           | vision, |         |      |           |                |        |           |            |
| ------------- | --- | --------- | -------- | ----------- | ----------- | --------- | ------- | ------- | ---- | --------- | -------------- | ------ | --------- | ---------- |
|               |     |           |          |             |             |           |         | For     | MER, | different | modalities     | within | the       | same video |
| acoustics,    | and | language. | Compared |             | to a single | modality, |         |         |      |           |                |        |           |            |
|               |     |           |          |             |             |           |         | segment | are  | often     | complementary, |        | providing | additional |
differentmodalitiesprovideuniqueandcomplementaryin-
|     |     |     |     |     |     |     |     | cues | for semantic |     | and emotional | disambiguation. |     | How- |
| --- | --- | --- | --- | --- | --- | --- | --- | ---- | ------------ | --- | ------------- | --------------- | --- | ---- |
ever,duetodifferencesinhoweachmodalitycapturesand
*Equalcontributions
†CorrespondingAuthor expresses information, as well as the varying amounts of
| 2575-7075/25/$31.00 ©2025 IEEE |     |     |     |     |     |     | 14314 |     |     |     |     |     |     |     |
| ------------------------------ | --- | --- | --- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- | --- |
DOI 10.1109/CVPR52734.2025.01335
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

information each modality contains across different video proposeUnimodalDistillationwithRouterSelectiontoad-
segments,therearisesmodalitybalancedilemmainmulti- dress❷. Inthisapproach,weincorporateasingle-modality
modallearning. Additionally,whendifferentmodalitiesare classificationheadintothemodelandcalculatethepredic-
fused, there tends to be a focus on invariant features [30], tionlosstoensurethattheunimodalfeaturespossesspredic-
which often leads to the neglect of modality-specific as- tivecapabilities. Subsequently,weimplementone-waydis-
pects,resultinginmodalityspecializationdisappearance. tillation[10,12,15,34]byaligningthemultimodalpredic-
|     |     |     |     |     |     |     | tivefeatureswiththeunimodalfeatures, |     |     |     | weightedbytheir |     |     |
| --- | --- | --- | --- | --- | --- | --- | ------------------------------------ | --- | --- | --- | --------------- | --- | --- |
Existingrelativemethodsprimarilyfocusonnaivelyin-
corporatingdifferentmodalityinformationthroughpopular importance. Thismethodallowsthemodality-specificfea-
turestoguidethelearningofmultimodalfeatures,ensuring
combinationtechniques[36,69],suchassimpleconcatena-
thatthepredictionresultsconsiderbothmodality-invariant
| tion [14, | 35], tensor | fusion | [63] | and so | on. Although | pre- |     |     |     |     |     |     |     |
| --------- | ----------- | ------ | ---- | ------ | ------------ | ---- | --- | --- | --- | --- | --- | --- | --- |
vious work has attempted to address the modality balance andmodality-specificaspects.
|     |     |     |     |     |     |     | We conducted |     | relevant | experiments | to validate |     | this ap- |
| --- | --- | --- | --- | --- | --- | --- | ------------ | --- | -------- | ----------- | ----------- | --- | -------- |
dilemmausingapproachessuchasmodalityimbalancereg-
ularization[11],multimodalcontrastivelearning[9],andhi- proach. Given the similarities between Multimodal Intent
|     |     |     |     |     |     |     | Recognition | (MIR) | and MER | [43, | 57, 58], | we applied | our |
| --- | --- | --- | --- | --- | --- | --- | ----------- | ----- | ------- | ---- | -------- | ---------- | --- |
erarchicalmodalityfusion[22,53],thesemethodsemploya
|     |     |     |     |     |     |     | method | to the MIR | task. | The main | contributions |     | of this |
| --- | --- | --- | --- | --- | --- | --- | ------ | ---------- | ----- | -------- | ------------- | --- | ------- |
unifiedfusionparadigmtoprocessallsamples,whichfails
toaccountfor❶thevaryingimportanceofdifferentmodal- workcanbesummarizedasfollows:
|           |          |          |          |     |             |         | • We tackle | the challenge |     | of modality | importance |     | varying |
| --------- | -------- | -------- | -------- | --- | ----------- | ------- | ----------- | ------------- | --- | ----------- | ---------- | --- | ------- |
| ities for | distinct | samples. | In fact, | the | differences | between |             |               |     |             |            |     |         |
modalities in conveying information are more pronounced acrosssamplesinfusion. UsingMixtureofModalityEx-
perts,wederiveadistinctweightdistributionpersample,
inemotionrecognitioncomparedtoothermultimodallearn-
ingtasks. AsshowninFig.1(a), individualsexpressemo- facilitatingadaptivemultimodalfusion.
tionsinconsistentlyacrossdifferentsamplesusingallthree • Recognizing that modality fusion often neglects single
modalitypredictiveability,weproposeUnimodalDistil-
| modalities. | Forinstance,onepersonmayexpressemotions |     |     |     |     |     |     |     |     |     |     |     |     |
| ----------- | --------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
morethroughtextandtone,whileanothermightusefacial lation with Router Selection. This method uses the pre-
|             |      |                |     |               |     |           | dictive | information | of each | modality | to  | guide the | fused |
| ----------- | ---- | -------------- | --- | ------------- | --- | --------- | ------- | ----------- | ------- | -------- | --- | --------- | ----- |
| expressions | more | predominantly. |     | Consequently, |     | different |         |             |         |          |     |           |       |
modalitiespossessvaryingabilitiestopredictemotions,and features, preserving modality-specific characteristics in
the significance of each modality during fusion fluctuates themultimodalfusion.
|          |              |        |     |           |       |            | • We conduct | experiments |     | on various | datasets, | including |     |
| -------- | ------------ | ------ | --- | --------- | ----- | ---------- | ------------ | ----------- | --- | ---------- | --------- | --------- | --- |
| based on | the specific | input. | On  | the other | hand, | to address |              |             |     |            |           |           |     |
modality specialization disappearance, related methodolo- CMU-MOSI[62],CMU-MOSEI[65],andMIntRec[66],
andachievesuperiororcomparableresultstostate-of-the-
giesintroducevariousmodalitydecouplingsolutionstopre-
servemodality-specificinformation[14,29,55],separating artmethods. WealsoextendourapproachfromMERto
each modality into invariant and specific spaces before fu- MIR,validatingtheeffectivenessofourmethod.
However,thesemethodsoften❷overlookthepredic-
sion.
tivecapabilityofunimodaldata,asillustratedinFig.1(b). 2.RelatedWorks
Althoughunimodaldatamaybelesscomprehensive,itssta-
2.1.MultimodalEmotionRecognition
| bility and                 | reliability | can | exceed                    | that of | multimodal | data in |            |         |             |       |      |             |     |
| -------------------------- | ----------- | --- | ------------------------- | ------- | ---------- | ------- | ---------- | ------- | ----------- | ----- | ---- | ----------- | --- |
| certaincontexts[16–18,48]. |             |     | Thismakesitavaluableaddi- |         |            |         |            |         |             |       |      |             |     |
|                            |             |     |                           |         |            |         | Multimodal | emotion | recognition | (MER) | aims | to leverage |     |
tiontocomplextasks,improvingmodelrobustness. multiple data sources—such as visual, acoustic, and text
In this paper, we propose Modality-Specific Enhanced modalities—tomoreaccuratelyidentifyandclassifyhuman
DynamicEmotionExperts(EMOE),whichconsistsoftwo emotions. Previous work in MER [4, 56, 67, 69] can gen-
First,dueto❶,weconsiderdesign- erally be categorized into two main directions: optimizing
primarycomponents.
ing a method that allows the model to autonomously learn modalityfusionandenhancingfeaturerepresentation.
the modality importance distribution for each sample. In- The first direction focuses on improving the integration
spiredbytheMixtureofExperts[3,6],weintroduceMix- of different modalities to ensure effective combination of
tureofModalityExperts. Here,aRouterNetworkassesses complementary information [69]. Early fusion techniques
the importance of each modality based on input features, primarily relied on simple operations like feature concate-
treating each modality channel as an expert rather than a nation [35]. Zadeh et al. [63] later introduced tensor fu-
singlenetwork. Additionally,thedominantmodalitiestend sion,whichenhancedperformancebyusingtrilineartensor
tosteerthelearningprocessduringmodeltraining,resulting decomposition to capture high-order interaction features.
in insufficient training of other modalities [36, 46, 47, 51] Morerecently,thefocushasshiftedtowardneuralnetwork-
and an overestimation of the dominant modality’s weight. basedmethods,suchasMulT[44],whichproposesamul-
Therefore, we also propose an experts balancing mecha- timodal transformer incorporating a cross-modal attention
nism based on router entropy loss to optimize the weight mechanism to effectively learn the underlying adaptations
distribution and address modality dominance. Second, we and correlations between different modalities. However,
14315
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

thesemethodstypicallyapplythesameparadigmtoallin- networksfordifferentmodalitiesasexpertsandusearouter
putsamples,neglectingthefactthattheimportanceofeach networktolearntheirimportanceweights,enhancingdata-
modality can vary depending on the specific sample. In a levelpersonalizationinmultimodallearning.
| different | line of | research, | Hazarika | et  | al. [14] | proposed |     |     |     |     |     |     |     |
| --------- | ------- | --------- | -------- | --- | -------- | -------- | --- | --- | --- | --- | --- | --- | --- |
decomposing multimodal features into modality-invariant 3.TheProposedMethod
| and modality-specific |     |     | components, | enabling |     | the learning |     |     |     |     |     |     |     |
| --------------------- | --- | --- | ----------- | -------- | --- | ------------ | --- | --- | --- | --- | --- | --- | --- |
3.1.Preliminaries
| of refined | multimodal |     | representations. |     | Subsequent | ap- |     |     |     |     |     |     |     |
| ---------- | ---------- | --- | ---------------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
Followingthetypicalmultimodalemotionrecognition[14,
proachesaddressingmodalityheterogeneityhaveprimarily
followed modality decoupling strategies. However, these 44],ourgoalistodetectsentimentsinvideosbyleveraging
methodsoftenneglectindividualmodalitystrengths,while multimodalsignals. ForagivenutteranceU,theinputcon-
addingchannelsmaycauseconflictsandredundancies.Our tainsthreesequencesoflow-levelfeaturescorrespondingto
method tackles this by dynamically weighting modalities language(l),visual(v),andacoustic(a)modalities. These
|     |     |     |     |     |     |     | sequencesarerepresentedasU |     |     | ∈   | RTl×dl, | U ∈ RTv×dv, |     |
| --- | --- | --- | --- | --- | --- | --- | -------------------------- | --- | --- | --- | ------- | ----------- | --- |
and using single modalities to guide fused features, ensur- l v
RTa×da.
ingabalancedmultimodalemotionprediction. U ∈ HereT representsthelengthoftheutter-
|     |     |     |     |     |     |     | a                     |     | m   |                            |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --------------------- | --- | --- | -------------------------- | --- | --- | --- |
|     |     |     |     |     |     |     | anceinmodalitym(e.g., |     |     | T denotesthenumberoftokens |     |     |     |
l
2.2.Imbalancedmultimodallearning
|            |           |                  |       |             |          |               | in the                                    | language | modality),                           | and d m | corresponds | to            | the di- |
| ---------- | --------- | ---------------- | ----- | ----------- | -------- | ------------- | ----------------------------------------- | -------- | ------------------------------------ | ------- | ----------- | ------------- | ------- |
|            |           |                  |       |             |          |               | mensionalityofthefeaturesforeachmodality. |          |                                      |         |             | Giventhese    |         |
| Recent     | studies   | have highlighted |       | the         | issue of | imbalanced    |                                           |          |                                      |         |             |               |         |
|            |           |                  |       |             |          |               | sequencesU                                |          | ,m∈{l,v,a},theprimarytaskistopredict |         |             |               |         |
| multimodal | learning, |                  | where | models tend | to       | favor certain |                                           | m        |                                      |         |             |               |         |
|            |           |                  |       |             |          |               | theaffectiveorientationoftheutteranceU.   |          |                                      |         |             | Theprediction |         |
modalitiesoverothers,negativelyimpactingoverallperfor-
|            |                 |         |            |         |              |             | iseitherfromapredefinedsetofC    |     |     |     | categories(y | ∈   | RC)or |
| ---------- | --------------- | ------- | ---------- | ------- | ------------ | ----------- | -------------------------------- | --- | --- | --- | ------------ | --- | ----- |
| mance [21, | 36].            | Various | strategies | have    | been         | proposed to |                                  |     |     |     |              |     |       |
|            |                 |         |            |         |              |             | asacontinuousintensityvariable(y |     |     |     | ∈R).         |     |       |
| address    | this challenge, |         | with       | the aim | of balancing | the op-     |                                  |     |     |     |              |     |       |
timization of individual modalities [8, 27, 49, 50]. Peng 3.2.MixtureofModalityExperts
| et al. [36] | introduced |     | a gradient    | modulation |              | strategy that |                            |      |                  |                           |             |     |        |
| ----------- | ---------- | --- | ------------- | ---------- | ------------ | ------------- | -------------------------- | ---- | ---------------- | ------------------------- | ----------- | --- | ------ |
|             |            |     |               |            |              |               | Weconsiderthreemodalities: |      |                  | language(L),visual(V),and |             |     |        |
| dynamically | adjusts    | the | contributions |            | of different | modali-       |                            |      |                  |                           |             |     |        |
|             |            |     |               |            |              |               | acoustic                   | (A). | Initially, three | distinct                  | 1D temporal |     | convo- |
tiesduringtraining,therebyreducingtheinfluenceofdom-
inant modalities. However, in this approach, modalities lutional layers are used to capture temporal patterns and
|     |     |     |     |     |     |     | extract | raw features | for each | modality, | denoted | as  | X ∈ |
| --- | --- | --- | --- | --- | --- | --- | ------- | ------------ | -------- | --------- | ------- | --- | --- |
with weaker expressive capabilities often hinder the learn- m
|             |     |          |             |     |           |            | RTm×dm, | where     | m ∈ {l,v,a}. | After           | this, | each modality |     |
| ----------- | --- | -------- | ----------- | --- | --------- | ---------- | ------- | --------- | ------------ | --------------- | ----- | ------------- | --- |
| ing process | of  | stronger | modalities. | In  | response, | Wei et al. |         |           |              |                 |       |               |     |
|             |     |          |             |     |           |            | obtains | a shallow | tensor       | representation, | and   | a simple      | en- |
[51]proposed”DiagnosingandRe-learning,”adaptivelyre-
|     |     |     |     |     |     |     | coder f | = E | (X ) is | used to extract | the | feature | infor- |
| --- | --- | --- | --- | --- | --- | --- | ------- | --- | ------- | --------------- | --- | ------- | ------ |
training weaker modalities for better balance. In contrast, m m m
|                                     |     |     |     |     |                |     | mationofeachmodality. |     |     | Here,f representsthelow-level |     |     |     |
| ----------------------------------- | --- | --- | --- | --- | -------------- | --- | --------------------- | --- | --- | ----------------------------- | --- | --- | --- |
| wetackletheissuefromthesamplelevel, |     |     |     |     | recognizingim- |     |                       |     |     | m                             |     |     |     |
featuresofthemodality,facilitatingsubsequentlearningin
| balances | across | modalities | for | specific | samples. | When a |     |     |     |     |     |     |     |
| -------- | ------ | ---------- | --- | -------- | -------- | ------ | --- | --- | --- | --- | --- | --- | --- |
therouternetworkandmodalityfusion.
| dominant | modality | drives | learning, | it  | risks inaccurate | pre- |     |     |     |     |     |     |     |
| -------- | -------- | ------ | --------- | --- | ---------------- | ---- | --- | --- | --- | --- | --- | --- | --- |
dictionsduetoinformationbias.Tosolvethis,weproposea Router network. In order to obtain importance weights
forvarioussamplesacrosseachmodality,wedesignanad-
dynamicmodalityweightingapproachtooptimizemodality
vancedrouternetworkthatoutputsarefinedsetofweights
| weightsduringtraining, |     |     | preventingover-relianceondomi- |     |     |     |                        |     |     |           |     |     |     |
| ---------------------- | --- | --- | ------------------------------ | --- | --- | --- | ---------------------- | --- | --- | --------- | --- | --- | --- |
|                        |     |     |                                |     |     |     | conditionedontheinput. |     |     | Formally, |     |     |     |
nantmodalitiesandpreservingthepredictivepowerofeach
modality,thusimprovingpredictions.
|                        |     |       |            |     |         |            |     | f   | =[f l ,f v ,f | a ],     |      |          |     |
| ---------------------- | --- | ----- | ---------- | --- | ------- | ---------- | --- | --- | ------------- | -------- | ---- | -------- | --- |
|                        |     |       |            |     |         |            |     |     |               | (cid:18) |      | (cid:19) |     |
| 2.3.Mixture-of-Experts |     |       |            |     |         |            |     |     |               |          | 1    |          | (1) |
|                        |     |       |            |     |         |            |     | W   | =G(f;θ)=σ     | α h      | (f)· | ,        |     |
|                        |     |       |            |     |         |            |     |     |               | i        | i    | t        |     |
| Mixture-of-Experts     |     | (MoE) | replicates |     | certain | components |     |     |               |          |      |          |     |
of a network into multiple instances, known as experts where [·,·] denotes feature concatenation, σ means scal-
[5,23,24]. Initiallyproposedtoenhancemodelprediction ing function (e.g., softmax) and G represents the router
performance, MoE leverages the cooperation and compe- network, parameterized by θ, composed of multiple linear
tition between multiple expert models. However, activat- layers interleaved with batch normalization and activation
ingallexpertsincreasescomputationalcosts. SparseMoE functions such. Here, W = {w ,w ,w } represents the
|     |     |     |     |     |     |     |     |     |     | t   | v a |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
(SMoE) [26, 28, 42, 70, 71] addresses this by activating weightsassociatedwitheachmodality,dynamicallylearned
only some experts, enhancing efficiency. SMoE is used to capture modality-specific contributions. We introduce
inmulti-tasklearning[6]fortask-specificexpertactivation a temperature value t in the router network to control the
and in model compression [28] to cut computational de- magnitudeoftheweightsandtoallowfine-grainedadjust-
mands. Inmultimodallearning,recenteffortsreplacedense ments for sharper or softer weight distributions. Of par-
layers with MoE structures to lower costs [68] or manage ticular note, in contrast to other MoE models that employ
missingmodalities[61]. Inspiredbypriorstudies,wetreat singlenetworksasexperts,weconsidereachmodalityasa
14316
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

W
|     |     | Language |     |     |     |     |     |     |         | UnimodalFeature |     |      | L a n g | u a g e |
| --- | --- | -------- | --- | --- | --- | --- | --- | --- | ------- | --------------- | --- | ---- | ------- | ------- |
|     |     |          |     |     |     |     |     |     | Combine |                 |     | 𝓛(#$ | F e a   | t u r e |
UnimodalEmbedding
|     |     |     | 𝑿 𝒍 |     |     |     |     |     |     |     |     | PC  |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Vision
|     |                     | This movie is  | noitcartxEerutaeF |             |        |     |        |            |     |     |     |      | Feature  |     |
| --- | ------------------- | -------------- | ----------------- | ----------- | ------ | --- | ------ | ---------- | --- | --- | --- | ---- | -------- | --- |
|     | absolutely amazing! |                |                   |             |        |     | Eq.(1) | W=𝒢 𝑓      |     |     |     |      |          |     |
|     |                     |                |                   |             |        |     |        |            |     |     |     | 𝓛!"# | Acoustic |     |
|     |                     |                |                   |             |        |     |        |            | W   |     |     |      | Feature  |     |
|     |                     |                |                   |             | concat |     |        | ecnatropmI |     |     |     |      |          |     |
|     |                     |                |                   | 𝒇 𝒍 =𝓔 𝒍 (𝑿 | 𝒍 )    |     |        |            |     |     |     |      | Fusion   |     |
Feature
|     |     | Vision |     |     |     |     |     |     |     |     | Distill | Eq.(11) |     |     |
| --- | --- | ------ | --- | --- | --- | --- | --- | --- | --- | --- | ------- | ------- | --- | --- |
Predictive
|     |     |     |     |     |     |                |     |          |     |     |     | 𝓛!' | PC Capability |     |
| --- | --- | --- | --- | --- | --- | -------------- | --- | -------- | --- | --- | --- | --- | ------------- | --- |
|     |     |     | 𝑿   |     |     | Router Network |     |          |     |     |     |     |               |     |
|     |     |     | 𝒗   |     |     |                |     | Modality |     |     |     |     |               |     |
FeatureFlow
noitcartxEerutaeF
|     |     |     |     |             |     |     | EXPERTS BALANCE |     |     |     |     |     | Weight    |     |
| --- | --- | --- | --- | ----------- | --- | --- | --------------- | --- | --- | --- | --- | --- | --------- | --- |
|     |     |     |     | 𝒇 𝒗 =𝓔 𝒗 (𝑿 | 𝒗 ) |     |                 |     |     |     |     |     | Direction |     |
MultimodalFeature
Positive
Acoustic
|     |     |     |     |     |     | 𝓛𝐞𝐧𝐭𝐫𝐨𝐩𝐲=𝑁$𝑊(×log	(𝑊() |     |     | W   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
logits
𝑿
𝒂
Fuse
|     |     |     |     | 𝒇 𝒂 =𝓔 𝒂 (𝑿 | 𝒂 ) | MultimodalEmbedding |     |     |     |     |     | 𝓛$!%&# |     |     |
| --- | --- | --- | --- | ----------- | --- | ------------------- | --- | --- | --- | --- | --- | ------ | --- | --- |
Negative
𝑓$=ℱ(𝑓%,𝑊)Eq.(2)
❶
Figure 2. Architecture illustration of EMOE. After the encoder, Mixture of Modality Experts passes the features through a router
networkthatlearnssample-specificweights. Theseweightsguidethefusionofmodalitieswithinthemultimodalembedding,formingthe
final multimodal feature (Sec. 3.2). ❷ The weights also highlight the significance of each modality, allowing features in the unimodal
embeddingtobeprioritizedaccordingly. ThroughUnimodalDistillation,criticalunimodalfeatureinformationistransferredtothemulti-
modalfeature,helpingretainmodality-specifictraits(Sec.3.3).
distinct expert and compute weights accordingly, enabling Experts balancing mechanism. Although Mixture of
morespecializedandpowerfulcapabilities. Modality Experts learns the basic modal importance capa-
Dynamic fusion strategy. After obtaining the corre- bilities, there still remains some bias in the learned modal
spondingmodalityweights,fusingthefeaturesfromdiffer- weights during specific tests due to the highly individual-
entmodalitiesbecomescrucial. Wedesignacorresponding ized nature of the importance distribution across samples.
transformer on the low-level features to extract their high- Therefore, we add a single-modality prediction head, to
levelfeaturesf′ ,m ∈ {l,v,a},whilealsoaddressingthe calculatetheimportanceofeachmodalityforeachsample
m
issueofunalignedsequencelengthsacrossdifferentmodal- basedonthepredictionresults,whichcanbeformulatedas:
| ities. | Next, | we focus | the | modality | fusion | methods, | illus- |     |     |     |     |     |     |     |
| ------ | ----- | -------- | --- | -------- | ------ | -------- | ------ | --- | --- | --- | --- | --- | --- | --- |
)2,
trated in Fig. 3. As we introduce the importance weights, c m =(y i −y˜ i,m
| weightedsummationisthemostintuitiveformoffusion: |     |     |     |     |     |     |     |     |     |             |     | 1   |     | (5) |
| ------------------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | ----------- | --- | --- | --- | --- |
|                                                  |     |     |     |     |     |     |     |     |     | I =softmax( |     | ),  |     |     |
c +ϵ
|     |     | f =F(f′,W) |     |     |     |     |     |     |     |     |     | m   |     |     |
| --- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
c
(2)
=w ×f′+w ×f′ +w ×f′, where y˜represents the predicted value for the correspond-
|              |               |             | l l            | v v           | a        | a       |         |             |                                              |           |              |              |            |         |
| ------------ | ------------- | ----------- | -------------- | ------------- | -------- | ------- | ------- | ----------- | -------------------------------------------- | --------- | ------------ | ------------ | ---------- | ------- |
|              |               |             |                |               |          |         |         | ing single  | modality,                                    | ϵ denotes |              | a very small | positive   | num-    |
| where        | f             | means fused | feature.       | Meanwhile,    |          | as many | exist-  |             |                                              |           |              |              |            |         |
|              |               | c           |                |               |          |         |         | berandI     | referstotheimportancecoefficientsforthethree |           |              |              |            |         |
| ing          | models        | rely on     | concatenation  | for           | modality | fusion, | we      |             |                                              |           |              |              |            |         |
|              |               |             |                |               |          |         |         | modalities. | SincevaryingmodalityweightsW                 |           |              |              | isdesigned |         |
| additionally |               | design      | an alternative | fusion        | method   | based   | on      |             |                                              |           |              |              |            |         |
|              |               |             |                |               |          |         |         | to best     | fit the importance                           |           | of different | modalities,  |            | we com- |
| feature      | concatenation |             | to ensure      | compatibility |          | and     | enhance |             |                                              |           |              |              |            |         |
pareitherewiththesimilarityinmodalityimportance:
thegeneralityofourapproach:
(cid:88)
|     |     | f =F(f′,W) |     |     |     |     |     |     | L   | =   |     | S(w ,I | ),  | (6) |
| --- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------ | --- | --- |
|     |     | c          |     |     |     |     |     |     |     | sim |     | m m    |     |     |
(3)
|     |     | =[w | ×f′,w | ×f′,w | ×f′]. |     |     |        |                          | m∈{l,v,a} |     |                    |     |     |
| --- | --- | --- | ----- | ----- | ----- | --- | --- | ------ | ------------------------ | --------- | --- | ------------------ | --- | --- |
|     |     |     | l l   | v v   | a     | a   |     |        |                          |           |     |                    |     |     |
|     |     |     |       |       |       |     |     | whereS | meanssimilarityfunction. |           |     | ThecomputedWeight- |     |     |
Thispaperadoptssummationasthedefaultfusionmethod
duetoitssuperioroverallperformance; furtherdetailswill ImportantSimilarityassistsinlearningtheclassificationca-
|     |           |         |      |          |           |          |     | pabilities | of individual | modalities, |     | thereby | supplementing |     |
| --- | --------- | ------- | ---- | -------- | --------- | -------- | --- | ---------- | ------------- | ----------- | --- | ------- | ------------- | --- |
| be  | discussed | in Sec. | 4.2. | Based on | the fused | features | ob- |            |               |             |     |         |               |     |
tainedinEq.(2)andEq.(3),wefurtherusethefusedmodal- themodalityimportanceinformation.
itypredictionheadtoobtainthepredictionresultyˆandcom- Furthermore,thedynamicallyweightedfusionapproach
|     |     |     |     |     |     |     |     | introducesanewproblem. |     |     | Inmultimodallearning,thereis |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---------------------- | --- | --- | ---------------------------- | --- | --- | --- |
putethelossfunctionusingthetrueresulty:
oftenadominantmodalitythatismoreeffectiveatconvey-
n
1 (cid:88) ing information and typically performs better in the early
|     |     | L   | =     | |y  | −yˆ|. |     | (4) |                   |     |                                    |     |     |     |     |
| --- | --- | --- | ----- | --- | ----- | --- | --- | ----------------- | --- | ---------------------------------- | --- | --- | --- | --- |
|     |     |     | multi | n i | i     |     |     |                   |     |                                    |     |     |     |     |
|     |     |     |       |     |       |     |     | stagesoftraining. |     | However,duetotheweightedfusion,the |     |     |     |     |
i=1
14317
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

features summation features concatenation To learn the specific information in each single modal-
ity,weproposeaunidirectionalknowledgedistillation[15]
w w
from the multimodal to the unimodal. However, this ap-
fusion fusion proach may introduce noise from less significant modal-
ities in certain samples, potentially misguiding the multi-
modalfeaturelearning. Tomitigatethisissue,weleverage
the modality importance weights W learned by the router
w w
networkmentionedinSec3.2toweightdifferentunimodal
Figure3. FusionMethodsComparison(Sec.3.2). left depicts information, emphasizing the modality information that is
theprocessofsummingmultimodalfeatureswithvaryingweights; morerelevanttothecurrentsample.
rightillustratesconcatenatingfeatureswithdistinctweights.
z =C(z ,z ,z ,W) (10)
model tends to focus excessively on this dominant modal- uni l v a
ity, neglecting the learning of other modalities, which re-
where z serves as a combining logit, z represents uni-
uni m
sults in an overestimation of its importance. To address
modallogits,andCreferstocombinefunction.Thespecific
this issue, we implement a router entropy loss to discour-
formofcombination(eithersummationorconcatenation)is
age the model from over-relying on the dominant modal-
determinedbytheprecedingmultimodalfusionmethod. In
ity, thereby preserving its ability to autonomously activate
thisway,thestrengthenedmodalityeffectivelytakesalead-
modality-specificexperts,asshownbelow:
ingroleintheknowledgedistillation:
(cid:88)
L entropy =N w m ×log(w m +ϵ), (7) L ud =D(z multi →z uni ), (11)
m∈{l,v,a}
z means multimodal logits, D represents one-way dis-
multi
where N represents the number of modality experts, and tillation, → is distillation direction. Thus, the multimodal
W m denotes the weight of the corresponding modality ex- prediction results effectively incorporate modality-specific
pert. Finally, we combine it with the similarity between information,drawingontheabilitiesofunimodal.
modality importance and the weights mentioned to derive
3.4.Objectiveoptimization
theMoMEbalanceloss:
Weintegratetheabovelossestoreachthefullobjective:
L =L +αL , (8)
balance entropy sim
L =L +λ L +λ L , (12)
total task 1 balance 2 ud
whereαisthescalingfactor.
whereL =L +L meanstheprimarytaskloss,λ
task multi uni 1
3.3.UnimodalDistillationwithRouterSelection
controlthemagnitudeoftherouternetwork,andλ regulate
2
Owing to the fact that the aforementioned modality fusion theimportanceofmodality-specificcomponents.
primarilyfocusesonthehomogeneityofthemodalities,the
modality-specificcomponentsmayalsocontainvaluablein- 4.Experiments
formation. Therefore, we leverage the predictive capabil-
Datasets. Considering the generality of our approach for
ities of single modalities to guide the learning of multi-
both MER and MIR tasks, we evaluate EMOE on the fol-
modal features, ensuring that they retain a level of shared
lowing three datasets: CMU-MOSI [62], CMU-MOSEI
commonalitywhilesimultaneouslycapturingthepredictive
[65] and MIntRec [66]. CMU-MOSI consists of 2,199
strengthsofmodality-specificcharacteristics.
monologuevideosamples,with1,284fortraining,229for
AsmentionedinSec3.2,weintroduceasingle-modality
validation,and686fortesting. Acousticandvisualfeatures
prediction head into the model. Since the multimodal ap-
are sampled at 12.5 Hz and 15 Hz, respectively. CMU-
proach still relies on the information from each modality,
MOSEIincludes22,856YouTubemoviereviewclips,with
we compute the loss function for single modalities to en-
16,326fortraining,1,871forvalidation,and4,659fortest-
surethattheyalsohavepredictivecapabilities:
ing. Acousticandvisualfeaturesaresampledat20Hzand
n 15Hz. Bothdatasetshavesentimentlabelsrangingfrom-3
1 (cid:88)
L = |y −y˜ |, m∈{l,v,a}, (highlynegative)to3(highlypositive). MIntReccontains
m n i=1 i i,m (9) 2,224samples,including1,334fortraining,445forvalida-
L =(L +L +L )/3, tion,and445fortesting.Itcomprises11intenttypesrelated
uni l v a
toemotionsorattitudesand9relatedtogoalachievement.
where L means the prediction loss for each modality, y˜ Evaluation Metric. For CMU-MOSI and CMU-MOSEI,
m
andyrepresenttheunimodalpredictionandthetruthvalue. we follow the previous works [14, 29] to evaluate EMOE
14318
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore. Restrictions apply.

Methods Setting ACC ↑ ACC ↑ F1↑ MAE↓ Methods Setting ACC ↑ ACC ↑ F1↑ MAE↓
7 2 7 2
EF-LSTM[52] 33.7 75.3 75.2 1.386 EF-LSTM[52] 47.4 78.2 77.9 0.620
LF-DNN[52] 31.5 78.4 78.3 0.972 LF-DNN[52] 51.7 83.5 83.1 0.568
TFN[63] 31.9 78.8 78.9 0.953 TFN[63] 50.9 80.4 80.7 0.574
LMF[32] 36.9 78.7 78.7 0.931 LMF[32] 52.3 84.7 84.5 0.564
MFN[64] 35.6 78.4 78.4 0.964 MFN[64] 50.8 84.0 84.0 0.574
Graph-MFN[65] 31.5 78.1 78.1 0.970 Graph-MFN[65] 51.6 84.6 84.5 0.553
MCTN[39] Aligned 33.1 79.3 80.0 0.963 MFM[45] Aligned 49.4 83.5 83.4 0.590
MulT[44] 35.1 80.0 80.1 0.936 MulT[44] 52.3 82.7 82.8 0.572
MISA[14]∗ 41.8 84.2 84.2 0.754 MISA[14]∗ 52.3 85.3 85.1 0.543
Self-MM[60]∗ 45.3 84.9 84.9 0.738 Self-MM[60]∗ 53.2 84.5 84.3 0.540
MMIM[13]∗ 45.8 84.6 84.5 0.717 MMIN[13]∗ 50.1 83.6 83.5 0.580
DMD[29]∗ 46.2 83.2 83.2 0.721 DMD[29]∗ 52.4 84.8 84.7 0.546
EMOE(Ours)∗ 47.7 85.4 85.4 0.710 EMOE(Ours)∗ 54.1 85.3 85.3 0.536
EF-LSTM[52] 31.0 73.6 74.5 1.420 EF-LSTM[52] 46.3 76.1 75.9 0.594
LF-DNN[52] 32.5 78.2 78.3 0.987 LF-DNN[52] 52.3 83.7 83.2 0.561
TFN[63] 35.3 76.5 76.6 0.995 TFN[63] 50.2 84.2 84.0 0.573
LMF[32] 31.1 79.1 79.1 0.963 LMF[32] 51.9 83.8 83.9 0.565
MFN[64] 34.7 80.0 80.1 0.971 MFN[64] 51.3 83.2 83.3 0.567
Graph-MFN[65] 34.4 79.4 79.2 0.930 Graph-MFN[65] 51.8 84.2 84.2 0.568
MCTN[39] Unaligned 31.9 77.1 77.3 1.033 MFM[45] Unaligned 52.0 82.3 82.5 0.572
MulT[44] 33.2 80.3 80.3 0.933 MulT[44] 53.2 84.0 84.0 0.556
MISA[14]∗ 43.6 83.8 83.9 0.742 MISA[14]∗ 51.0 84.8 84.8 0.557
Self-MM[60]∗ 45.7 83.4 83.6 0.724 Self-MM[60]∗ 52.9 85.3 84.8 0.535
MMIM[13]∗ 45.9 83.4 83.4 0.777 MMIN[13]∗ 52.6 81.5 81.3 0.578
DMD[29]∗ 46.7 84.0 84.0 0.721 DMD[29]∗ 53.1 84.7 84.7 0.536
EMOE(Ours)∗ 47.8 85.4 85.3 0.697 EMOE(Ours)∗ 53.9 85.5 85.5 0.530
Table 1. Comparison on CMU-MOSI dataset. Bold is the best. Table2. ComparisononCMU-MOSEIdataset. Boldisthebest.
ACC ,ACC andF1valuesareshownaspercentages.*indicates ACC ,ACC andF1valuesareshownaspercentages.*indicates
7 2 7 2
BERT-basedlanguagefeatures.SeedetailsinSec.4.1. BERT-basedlanguagefeatures.SeedetailsinSec.4.1.
Methods ACC↑ F1↑ P↑ R↑
by using the metrics: 7-class Accuracy (ACC-7), Binary
MAG-BERT[41] 70.34 68.19 68.31 69.36
Accuracy (ACC-2), F1-score (F1), and Mean-absolute Er-
MulT[44] 72.58 69.36 70.73 69.47
ror (MAE). For MIntRec, we follow the standard protocol
MISA[14] 72.36 70.57 71.24 70.41
from the previous work [43, 66], evaluating the results via EMOE(Ours) 72.58 70.73 72.08 70.86
thefollowingmetrics:Accuracy(ACC),F1-score(F1),Pre-
Table3. ComparisononMIntRecdataset. Boldisthebest. ACC,
cision(P),andRecall(R)fortheintentrecognition. F1,PandRvaluesareshownaspercentages.RefertoSec.4.1.
Implementation details. For CMU-MOSI and CMU-
achieves better accuracy than other MER methods under
MOSEI, we utilize 300-dimensional GloVe language fea-
both unaligned and aligned settings. It is worth high-
tures[37]and768-dimensionalBERT-base-uncasedhidden
lighting that EMOE exhibits significant improvements in
states [25]. Facet [2] provides 35 facial action unit visual
ACC ,achieving1.5%increaseoverDMD[29](47.7%vs.
features, and COVAREP [7] offers 74-dimensional acous- 7
46.2%) in the aligned setting and a 1.1% increase (47.8%
tic features. On MIntRec, dimensions for text, visual, and
vs. 46.7%) in the unaligned setting on the CMU-MOSI
acoustic features are 768, 256, and 768, respectively. The
dataset. Likewise, other metrics also demonstrate varying
experimentalresultsareobtainedbyselectingthepeakval-
degrees of improvement. For example, the F1 score in-
ues under the same conditions. Optimal values for α, λ ,
1 creasedby0.5%(85.4%vs. 84.9%)comparedtoSelf-MM
andλ aresetto0.1,withafixedtemperatureof0.1based
2 [60]. Such improvements are also observed on the CMU-
on validation performance. Experiments are conducted on
MOSEIdataset. Comparewiththesestate-of-the-artmeth-
aPyTorchframeworkusinganRTX4090GPUwith24GB
ods that adopt a unified fusion paradigm (such as tensor
memory,withabatchsizeof16andtrainingfor50epochs.
fusion, graph convolutional networks, and gating mecha-
nisms), the proposed EMOE efficiently learns the impor-
4.1.Comparisonwiththestate-of-the-art
tanceofdifferentmodalitiesforeachsampleandperforms
Results on the MER dataset. We compare EMOE with dynamicmodalityfusionaccordingly. Further, wealsore-
the current state-of-the-art MER methods under the same tainthepredictivecapabilityofunimodalmodelsbylever-
datasetsettings(unalignedoraligned). Tab.1andTab.2il- aging unimodal guidance for multimodal feature learning,
lustratethecomparisononCMU-MOSIandCMU-MOSEI which ensures that multimodal learning accounts for both
datasets, respectively. Obviously, our proposed EMOE thehomogeneityandheterogeneityofthemodalities.
14319
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore. Restrictions apply.

𝑨𝑪𝑪𝟕 𝑴𝑨𝑬 𝑨𝑪𝑪𝟕 𝑴𝑨𝑬 𝑨𝑪𝑪𝟕 𝑴𝑨𝑬 𝑨𝑪𝑪𝟕 𝑴𝑨𝑬
65 0.5 65 0.5 65 0.5 65 0.5
𝐀𝐂𝐂𝟕 𝐀𝐂𝐂𝟕 𝐀𝐂𝐂𝟕 𝐀𝐂𝐂𝟕
55 𝐌𝐀𝐄 0.55 55 𝐌𝐀𝐄 0.55 55 𝐌𝐀𝐄 0.55 55 𝐌𝐀𝐄 0.55
45 0.6 45 0.6 45 0.6 45 0.6
35 0.65 35 0.65 35 0.65 35 0.65
25 0.7 25 0.7 25 0.7 25 0.7
0.01 0.05 0.1 0.5 1 0.01 0.05 0.1 0.5 1 0.01 0.05 0.1 0.5 1 0.05 0.1 0.5 1
𝜶 𝝀 𝝀 𝒕
𝟏 𝟐
Figure4. SensitivityanalysisonMERdatasets. Theresultsareobtainedbyvaryingthevalueofthecorrespondinghyperparameter,while
fixingtheotherhyper-parameterstothevaluesadoptedintheexperiments.RefertoSec.4.2.
of MER, indicating that dynamically fusing features from
MoME UD ACC ACC F1 MAE
7 2
different modalities based on their importance at the sam-
43.0 84.3 84.4 0.751
✓ 46.2 85.2 85.1 0.716 ple level enables the model to better utilize useful infor-
✓ 45.0 84.8 84.7 0.748 mationfromeachmodalityformultimodalinformationfu-
✓ ✓ 47.7 85.4 85.4 0.710 sion. We also conduct ablation experiments on the expert
Table4.AblationstudyofthekeycomponentsinEMOEonMOSI balancemechanisminMoME.AsillustratedinTab.5, the
dataset.PleaseseeSec.4.2fordetails. weightandcontributionsimilarityloss,alongwiththerout-
ing entropy loss, significantly improve the model’s perfor-
Methods ACC ACC F1
7 2 mance. Secondly, we observe that incorporating UD into
Ours(w/oRE) 45.3 85.1 85.1
themodelyieldsnotableimprovements, particularlyinthe
Ours(w/oWIS) 46.8 85.3 85.3
ACC (47.7%vs. 46.2%)forcoarse-grainedclassification.
Ours 47.8 85.4 85.4 7
This suggests that during modal fusion, there is often a
Table 5. Ablation study of the balancing mechanism in EMOE
onMOSIdataset. REisrouterentropyloss,andWISisweight- focus on the homogeneity between modalities, which can
importancesimilarityloss.PleaseseeSec.4.2fordetails. leadtotheneglectofvaluablecoarse-grainedclassification
information provided by individual modalities. UD effec-
Methods Setting ACC 7 ACC 2 F1 tively supplements this modality-specific information, fill-
Sum Aligned 47.7 85.4 85.4 ing in the gaps left by fusion alone. Thirdly, to further
Concat 45.9 85.5 85.5
demonstratethegeneralityofMoME,weconductcompar-
Sum 47.8 85.4 85.3
Unaligned ative experiments with different fusion strategies (summa-
Concat 47.4 85.4 85.4
tionandconcatenation),asshowninTab.6. Theresultsof
Table 6. Fusion methods comparison on MOSI dataset. Sum is
different fusion strategies are fairly close, suggesting that
summationandconcatisconcatenation.SeeSec.4.2fordetails.
weightedconcatenationcanstillcapturethe importanceof
Results on the MIR dataset. To further validate the per- differentmodalities, achievingdynamicfusion. Therefore,
formance of EMOE, we evaluate the effectiveness on the our approach can serve, to some extent, as a paradigm for
MIntRec dataset and report the results in Tab. 3. Com- solvingsuchproblems,withbroadapplicability.
parewithMISA[14],EMOEdemonstratessuperiorperfor-
Sensitivity analysis. To demonstrate the EMOE’s ro-
mance,particularlywithPrecisionimprovingfrom71.24%
bustness, we conduct the sensitivity analysis for hyper-
to72.08%. Othermetricsalsoshowvaryingdegreesofim-
parameters. Since the focus is on the model’s overall per-
provement. Actually, similar to MER, MIR involves the
formance,wetestmultiplesettingsofthelossparametersα,
classification of human intentions. The complexity of the
λ ,andλ ,aswellasthetemperaturevaluetoftherouting
1 2
human mental world results in varying sample-level im-
network, under both aligned and unaligned configurations
portance across different modalities (language, visual, and
ontheMOSIandMOSEIdatasets. Inparticular,thesensi-
acoustic) when expressing intentions. Therefore, the pro-
tivityanalysisisconductedbyvaryingthevalueofthecor-
posedEMOEalsoachievesoutstandingperformancewhen
responding hyper-parameter, while fixing the other hyper-
appliedtotheMIRtask,outperformingothermethods.
parameterstothevaluesadoptedintheexperiments. Fig.4
presentstheaveragedresultsofdifferentparametersacross
4.2.Ablationstudy
variousdatasets,illustratingthattheoverallmetricsremain
Quantitativeanalysis. WeevaluatetheeffectsofEMOE’s relatively stable. Notably, when the temperature value t is
key components on MOSI dataset, including Mixture of toolow,itcausesacatastrophicdisproportionintheinitial
ModalityExpert(MoME),UnimodalDistillation(UD).The weights of the router network, so we excluded those ex-
resultsareshowninTab.4.Ourobservationsareasfollows. treme outliers from the analysis. Overall, it is evident that
Firstly, MoME significantly improves the performance the performance of the proposed approach is not sensitive
14320
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore. Restrictions apply.

|     | (a) EMOE (w/o MoME., UD.) |     |          |     | (b) EMOE (w/o UD.) |     |     |     |          | (c) EMOE |     |     |     |
| --- | ------------------------- | --- | -------- | --- | ------------------ | --- | --- | --- | -------- | -------- | --- | --- | --- |
|     |                           |     | Negative |     |                    |     |     |     | Positive |          |     |     |     |
Figure5. T-SNEvisualizationoffeaturedistributiononMOSI.Thelighterthecolor,themorepositivetheemotion. EMOEdemonstrates
promisingperformanceintheemotioncategory.PleaserefertoSec.4.2.
duringfusionbasedonitssingle-modalitypredictioncapa-
L
|     |     |     |     |     | ecnatropmi ytiladom | bility.                            | We  | then compare |     | these | contributions |                   | to the modal- |
| --- | --- | --- | --- | --- | ------------------- | ---------------------------------- | --- | ------------ | --- | ----- | ------------- | ----------------- | ------------- |
|     |     |     |     |     |                     | ityweightsobtainedthroughtraining. |     |              |     |       |               | Darkercolorblocks |               |
V
|     |     |     |     |     |     | indicate   | a   | higher     | proportion. |           | The results | indicate | that the    |
| --- | --- | --- | --- | --- | --- | ---------- | --- | ---------- | ----------- | --------- | ----------- | -------- | ----------- |
|     |     |     |     |     |     | predictive |     | efficiency | of          | different | weights     | vary     | across sam- |
A
ples,underscoringtheimportanceofMoME.Additionally,
weobserveastrongcorrelationbetweenthelearnedmodal-
L
|     |     |     |     |     |     | ity | weights | and | their respective |     | predictive | efficiency. | This |
| --- | --- | --- | --- | --- | --- | --- | ------- | --- | ---------------- | --- | ---------- | ----------- | ---- |
sthgiew ytiladom
|     |     |     |     |     |     | alignment                                             |     | suggests | that | the model | effectively |     | captures and |
| --- | --- | --- | --- | --- | --- | ----------------------------------------------------- | --- | -------- | ---- | --------- | ----------- | --- | ------------ |
| V   |     |     |     |     |     | utilizestherelevanceofeachmodality,furtherdemonstrat- |     |          |      |           |             |     |              |
ingtheefficiencyandversatilityofourproposedmethod.
A
samples
| Figure 6. | Visualization | of   | modality importance |           | and modality | 5.Conclusion |     |     |     |     |     |     |     |
| --------- | ------------- | ---- | ------------------- | --------- | ------------ | ------------ | --- | --- | --- | --- | --- | --- | --- |
| weight on | MOSI. The     | ones | with frames         | represent | the maximum  |              |     |     |     |     |     |     |     |
valuesineachcolumn.PleaserefertoSec.4.2. In this paper, we explore the issue of inconsistent modal-
|     |     |     |     |     |     | ity | importance | across |     | different | input | samples | in the mul- |
| --- | --- | --- | --- | --- | --- | --- | ---------- | ------ | --- | --------- | ----- | ------- | ----------- |
tothevaluesofthehyper-parameters. timodal emotion recognition task. Our work introduces
Visualization of feature distribution. To prove the ef- a simple yet effective method for dynamic modality fu-
fectiveness of the method, we visualize the feature distri- sion, namely Modality-Specific Enhanced Dynamic Emo-
butionsofEMOE,EMOE(w/oMoME.,UD.),andEMOE tion Experts (EMOE). We utilize the Mixture of Modality
(w/o UD.) in Fig. 5 for a quantitative comparison. Here, Expertstocalculatetheimportanceweightsofeachmodal-
|           |        |      |           |              |         | ity, | achieving | sample-level |     | dynamic |     | fusion. | Additionally, |
| --------- | ------ | ---- | --------- | ------------ | ------- | ---- | --------- | ------------ | --- | ------- | --- | ------- | ------------- |
| EMOE (w/o | MoME., | UD.) | refers to | the baseline | without |      |           |              |     |         |     |         |               |
MoMEandUD,whileEMOE(w/oUD.)representsEMOE weguidemultimodallearningthroughsingle-modalfeature
with only MoME included. To visualize the feature distri- distillation,endowingthepredictionresultswithmodality-
bution,weusethetestsetoftheCMU-MOSIdatasetasour specificinformation. TheeffectivenessofEMOEhasbeen
sample. t-SNE projects selected sample features into 2D thoroughly validated against numerous popular counter-
|              |      |      |              |     |              | parts | across | various | MER | and | MIR | tasks. | We hope this |
| ------------ | ---- | ---- | ------------ | --- | ------------ | ----- | ------ | ------- | --- | --- | --- | ------ | ------------ |
| space. Under | EMOE | (w/o | MoME., UD.), | the | distribution |       |        |         |     |     |     |        |              |
is irregular. EMOE (w/o UD.) improves it slightly, while work will serve as a multimodal fusion paradigm, paving
EMOE results show a more compact and consistent distri- thewayforfutureresearchonrelatedproblems.
bution aligned with emotional intensity. It is important to Acknowledgement. ThisresearchissupportedbytheNa-
| note that | since this | is a regression | task, | the ideal | outcome |        |     |          |     |             |     |         |          |
| --------- | ---------- | --------------- | ----- | --------- | ------- | ------ | --- | -------- | --- | ----------- | --- | ------- | -------- |
|           |            |                 |       |           |         | tional | Key | Research | and | Development |     | Project | of China |
isagradient-likedistribution,notclustering.Therefore,our
(2024YFC3308400),theNationalNaturalScienceFounda-
resultsindicatethatEMOEenhancesfeaturedistinctiveness tionofChina(Grants62272354,62361166629,62176188,
andbetterpredictsemotions.
|     |     |     |     |     |     | 623B2080), |     | the | Major | Project | of Science |     | and Technol- |
| --- | --- | --- | --- | --- | --- | ---------- | --- | --- | ----- | ------- | ---------- | --- | ------------ |
Visualization of the modality weight. To demonstrate ogy Innovation of Hubei Province (2024BCA003) and
the effectiveness of MoME, we visualize modality impor- the Wuhan University Undergraduate Innovation Research
tance and the modality weights across different samples, FundProject.ThesupercomputingsystemattheSupercom-
as shown in Fig. 6. We select some samples from the putingCenterofWuhanUniversitysupportsthenumerical
MOSI dataset and measured each modality’s importance calculationsinthispaper.
14321
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

References ing using version control. In RTSS, pages 145–157. IEEE,
|          |              |     |     |              |       |     |      | 2023. 2                         |     |     |     |                    |     |
| -------- | ------------ | --- | --- | ------------ | ----- | --- | ---- | ------------------------------- | --- | --- | --- | ------------------ | --- |
| [1] Yang | Bai, Yucheng | Ji, | Min | Cao, Jinqiao | Wang, | and | Mang |                                 |     |     |     |                    |     |
|          |              |     |     |              |       |     |      | [17] WenkeHuang,MangYe,andBoDu. |     |     |     | Learnfromothersand |     |
Ye. Chat-basedpersonretrievalviadialogue-refinedcross-
|                 |     |              |     |     |     |     |     | beyourselfinheterogeneousfederatedlearning. |     |     |     |     | InCVPR, |
| --------------- | --- | ------------ | --- | --- | --- | --- | --- | ------------------------------------------- | --- | --- | --- | --- | ------- |
| modalalignment. |     | InCVPR,2025. |     | 1   |     |     |     |                                             |     |     |     |     |         |
2022.
| [2] Tadas | Baltrusaitis, |     | Peter   | Robinson, | and    | Louis-Philippe |       |                                          |     |     |     |     |            |
| --------- | ------------- | --- | ------- | --------- | ------ | -------------- | ----- | ---------------------------------------- | --- | --- | --- | --- | ---------- |
|           |               |     |         |           |        |                |       | [18] WenkeHuang,MangYe,ZekunShi,andBoDu. |     |     |     |     | Generaliz- |
| Morency.  | Openface:     |     | an open | source    | facial | behavior       | anal- |                                          |     |     |     |     |            |
ableheterogeneousfederatedcross-correlationandinstance
| ysistoolkit. |      | InWACV,pages1–10.IEEE,2016. |     |       |      | 6     |         |                                               |     |                |     |     |     |
| ------------ | ---- | --------------------------- | --- | ----- | ---- | ----- | ------- | --------------------------------------------- | --- | -------------- | --- | --- | --- |
|              |      |                             |     |       |      |       |         | similaritylearning.                           |     | IEEEPAMI,2023. |     | 2   |     |
| [3] Weilin   | Cai, | Juyong Jiang,               | Fan | Wang, | Jing | Tang, | Sunghun |                                               |     |                |     |     |     |
|              |      |                             |     |       |      |       |         | [19] WenkeHuang,MangYe,ZekunShi,HeLi,andBoDu. |     |                |     |     | Re- |
Kim,andJiayiHuang.Asurveyonmixtureofexperts.arXiv
|                                |       |                 |         |                 |     |            |       | thinkingfederatedlearningwithdomainshift: |               |     |                           |                | Aprototype |
| ------------------------------ | ----- | --------------- | ------- | --------------- | --- | ---------- | ----- | ----------------------------------------- | ------------- | --- | ------------------------- | -------------- | ---------- |
| preprintarXiv:2407.06204,2024. |       |                 |         | 2               |     |            |       |                                           |               |     |                           |                |            |
|                                |       |                 |         |                 |     |            |       | view. InCVPR,2023.                        |               | 1   |                           |                |            |
| [4] Feiyu                      | Chen, | Jie Shao,       | Shuyuan | Zhu,            | and | Heng Tao   | Shen. |                                           |               |     |                           |                |            |
|                                |       |                 |         |                 |     |            |       | [20] Wenke                                | Huang, Mang   | Ye, | Zekun                     | Shi, Guancheng | Wan, He    |
| Multivariate,                  |       | multi-frequency |         | and multimodal: |     | Rethinking |       |                                           |               |     |                           |                |            |
|                                |       |                 |         |                 |     |            |       | Li, BoDu,                                 | andQiangYang. |     | Afederatedlearningforgen- |                |            |
graphneuralnetworksforemotionrecognitioninconversa-
|              |                               |         |          |      |          |     |          | eralization,   | robustness, | fairness: |       | A survey | and benchmark. |
| ------------ | ----------------------------- | ------- | -------- | ---- | -------- | --- | -------- | -------------- | ----------- | --------- | ----- | -------- | -------------- |
| tion.        | InCVPR,pages10761–10770,2023. |         |          |      |          | 2   |          |                |             |           |       |          |                |
|              |                               |         |          |      |          |     |          | IEEEPAMI,2024. |             | 1         |       |          |                |
| [5] Ke Chen, | Lei                           | Xu, and | Huisheng | Chi. | Improved |     | learning |                |             |           |       |          |                |
|              |                               |         |          |      |          |     |          | [21] Yu Huang, | Junyang     | Lin,      | Chang | Zhou,    | Hongxia Yang,  |
algorithmsformixtureofexpertsinmulticlassclassification.
|                                      |     |     |     |     |     |     |     | and Longbo     | Huang. | Modality    |         | competition: | What makes     |
| ------------------------------------ | --- | --- | --- | --- | --- | --- | --- | -------------- | ------ | ----------- | ------- | ------------ | -------------- |
| Neuralnetworks,12(9):1229–1252,1999. |     |     |     |     |     | 3   |     |                |        |             |         |              |                |
|                                      |     |     |     |     |     |     |     | joint training | of     | multi-modal | network | fail         | in deep learn- |
[6] TianlongChen,XuxiChen,XianzhiDu,AbdullahRashwan, InICML,pages9226–9259.PMLR,2022.
ing?(provably).
| Fan | Yang, Huizhong |     | Chen, | Zhangyang | Wang, | and | Yeqing |     |     |     |     |     |     |
| --- | -------------- | --- | ----- | --------- | ----- | --- | ------ | --- | --- | --- | --- | --- | --- |
3
| Li. | Adamv-moe: | Adaptive |     | multi-task | vision | mixture-of- |     |              |              |      |       |            |            |
| --- | ---------- | -------- | --- | ---------- | ------ | ----------- | --- | ------------ | ------------ | ---- | ----- | ---------- | ---------- |
|     |            |          |     |            |        |             |     | [22] Zhijian | Huang, Sihao | Lin, | Guiyu | Liu, Mukun | Luo, Chao- |
InICCV,pages17346–17357,2023.
experts. 2,3 qiang Ye, Hang Xu, Xiaojun Chang, and Xiaodan Liang.
| [7] Gilles               | Degottex,  | John | Kane,  | Thomas                      | Drugman, |     | Tuomo   |                                 |                                                |     |                        |     |     |
| ------------------------ | ---------- | ---- | ------ | --------------------------- | -------- | --- | ------- | ------------------------------- | ---------------------------------------------- | --- | ---------------------- | --- | --- |
|                          |            |      |        |                             |          |     |         | Fuller:                         | Unifiedmulti-modalitymulti-task3dperceptionvia |     |                        |     |     |
| Raitio,andStefanScherer. |            |      |        | Covarep—acollaborativevoice |          |     |         |                                 |                                                |     |                        |     |     |
|                          |            |      |        |                             |          |     |         | multi-levelgradientcalibration. |                                                |     | InICCV,pages3502–3511, |     |     |
| analysis                 | repository | for  | speech | technologies.               |          | In  | ICASSP, |                                 |                                                |     |                        |     |     |
|                          |            |      |        |                             |          |     |         | 2023. 2                         |                                                |     |                        |     |     |
pages960–964.IEEE,2014. 6 [23] Robert A Jacobs, Michael I Jordan, Steven J Nowlan, and
[8] YunfengFan,WenchaoXu,HaozhaoWang,JunxiaoWang, GeoffreyEHinton.Adaptivemixturesoflocalexperts.Neu-
| andSongGuo.      |     | Pmr:                          | Prototypicalmodalrebalanceformul- |     |     |     |     |                                                          |     |     |     |     |     |
| ---------------- | --- | ----------------------------- | --------------------------------- | --- | --- | --- | --- | -------------------------------------------------------- | --- | --- | --- | --- | --- |
|                  |     |                               |                                   |     |     |     |     | ralcomputation,3(1):79–87,1991.                          |     |     |     | 3   |     |
| timodallearning. |     | InCVPR,pages20029–20038,2023. |                                   |     |     |     | 3   |                                                          |     |     |     |     |     |
|                  |     |                               |                                   |     |     |     |     | [24] MichaelIJordanandRobertAJacobs.Hierarchicalmixtures |     |     |     |     |     |
[9] Yunfeng Fan, Wenchao Xu, Haozhao Wang, Junhong Liu, ofexpertsandtheemalgorithm. Neuralcomputation,6(2):
| andSongGuo. |                              | Detachedandinteractivemultimodallearn- |     |     |     |     |     | 181–214,1994.     | 3        |     |       |        |                  |
| ----------- | ---------------------------- | -------------------------------------- | --- | --- | --- | --- | --- | ----------------- | -------- | --- | ----- | ------ | ---------------- |
| ing.        | InACMMM,pages5470–5478,2024. |                                        |     |     |     | 2   |     |                   |          |     |       |        |                  |
|             |                              |                                        |     |     |     |     |     | [25] Jacob Devlin | Ming-Wei |     | Chang | Kenton | and Lee Kristina |
[10] Tommaso Furlanello, Zachary Lipton, Michael Tschannen, Toutanova. Bert: Pre-training of deep bidirectional trans-
LaurentItti,andAnimaAnandkumar.Bornagainneuralnet- formersforlanguageunderstanding.InNAACL,pages4171–
| works.         | InICML,pages1607–1616,2018. |           |           |     |          | 2   |       | 4186,2019.                                          | 6   |     |     |     |     |
| -------------- | --------------------------- | --------- | --------- | --- | -------- | --- | ----- | --------------------------------------------------- | --- | --- | --- | --- | --- |
| [11] Itai Gat, | Idan                        | Schwartz, | Alexander |     | Schwing, | and | Tamir |                                                     |     |     |     |     |     |
|                |                             |           |           |     |          |     |       | [26] DmitryLepikhin,HyoukJoongLee,YuanzhongXu,Dehao |     |     |     |     |     |
Hazan. Removingbiasinmulti-modalclassifiers: Regular- Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam
ization by maximizing functional entropies. NeurIPS, 33: Shazeer, andZhifengChen. Gshard: Scalinggiantmodels
3197–3208,2020. 2 withconditionalcomputationandautomaticsharding. arXiv
[12] QiushanGuo,XinjiangWang,YichaoWu,ZhipengYu,Ding preprintarXiv:2006.16668,2020. 3
Liang,XiaolinHu,andPingLuo. Onlineknowledgedistil- [27] HongLi, XingyuLi, PengboHu, YinuoLei, ChunxiaoLi,
lation via collaborative learning. In CVPR, pages 11020– andYiZhou.Boostingmulti-modalmodelperformancewith
11029,2020. 2 adaptivegradientmodulation.InICCV,pages22214–22224,
| [13] Wei | Han, Hui | Chen, | and Soujanya |     | Poria. | Improving | mul- | 2023. 3 |     |     |     |     |     |
| -------- | -------- | ----- | ------------ | --- | ------ | --------- | ---- | ------- | --- | --- | --- | --- | --- |
timodal fusion with hierarchical mutual information maxi- [28] PingzhiLi,ZhenyuZhang,PrateekYadav,Yi-LinSung,Yu
mizationformultimodalsentimentanalysis. arXivpreprint Cheng,MohitBansal,andTianlongChen.Merge,thencom-
arXiv:2109.00412,2021. 6 press: Demystifyefficientsmoewithhintsfromitsrouting
[14] Devamanyu Hazarika, Roger Zimmermann, and Soujanya policy. arXivpreprintarXiv:2310.01334,2023. 3
Poria. Misa: Modality-invariant and-specific representa- [29] Yong Li, Yuanzhi Wang, and Zhen Cui. Decoupled multi-
tionsformultimodalsentimentanalysis.InACMMM,pages modal distilling for emotion recognition. In CVPR, pages
| 1122–1131,2020. |     | 2,3,5,6,7 |     |     |     |     |     | 6631–6640,2023. |     | 2,5,6 |     |     |     |
| --------------- | --- | --------- | --- | --- | --- | --- | --- | --------------- | --- | ----- | --- | --- | --- |
[15] GeoffreyHinton,OriolVinyals,andJeffDean.Distillingthe [30] Paul Pu Liang, Yiwei Lyu, Xiang Fan, Jeffrey Tsaw,
knowledgeinaneuralnetwork.InNeurIPSWorkshop,2015. YudongLiu,ShentongMo,DaniYogatama,Louis-Philippe
| 2,5 |     |     |     |     |     |     |     | Morency,andRuslanSalakhutdinov. |     |     |     | High-modalitymulti- |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ------------------------------- | --- | --- | --- | ------------------- | --- |
[16] Ming Hu, Zeke Xia, Dengke Yan, Zhihao Yue, Jun Xia, modaltransformer: Quantifyingmodality&interactionhet-
Yihao Huang, Yang Liu, and Mingsong Chen. Gitfl: erogeneityforhigh-modalityrepresentationlearning. arXiv
Uncertainty-aware real-time asynchronous federated learn- preprintarXiv:2203.01311,2022. 2
14322
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore.  Restrictions apply.

[31] ZhentaoLiu,MinWu,WeihuaCao,LuefengChen,Jianping [46] An Wang, Xingwu Sun, Ruobing Xie, Shuaipeng Li, Jiaqi
Xu, Ri Zhang, Mengtian Zhou, and Junwei Mao. A facial Zhu, ZhenYang, PinxueZhao, JNHan, ZhanhuiKang, Di
expressionemotionrecognitionbasedhuman-robotinterac- Wang, et al. Hmoe: Heterogeneous mixture of experts for
tionsystem. IEEE/CAAJournalofAutomaticaSinica,4(4): languagemodeling.arXivpreprintarXiv:2408.10681,2024.
668–676,2017. 1 2
[32] Zhun Liu, Ying Shen, Varun Bharadhwaj Lakshmi- [47] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and
narasimhan, Paul Pu Liang, Amir Zadeh, and Louis- DamaiDai. Auxiliary-loss-freeloadbalancingstrategyfor
Philippe Morency. Efficient low-rank multimodal fusion mixture-of-experts. arXivpreprintarXiv:2408.15664,2024.
withmodality-specificfactors. InACL,2018. 6 2
[33] Prem Melville, Wojciech Gryc, and Richard D Lawrence. [48] WeiyaoWang,DuTran,andMattFeiszli.Whatmakestrain-
Sentimentanalysisofblogsbycombininglexicalknowledge ing multi-modal classification networks hard? In CVPR,
withtextclassification. InKDD,pages1275–1284,2009. 1 pages12695–12705,2020. 2
[34] Seyed Iman Mirzadeh, Mehrdad Farajtabar, Ang Li, Nir [49] Yake Wei and Di Hu. Mmpareto: Boosting multimodal
Levine,AkihiroMatsukawa,andHassanGhasemzadeh. Im- learningwithinnocentunimodalassistance. arXivpreprint
provedknowledgedistillationviateacherassistant.InAAAI, arXiv:2405.17730,2024. 3
pages5191–5198,2020. 2 [50] YakeWei,RuoxuanFeng,ZiheWang,andDiHu.Enhancing
[35] Louis-Philippe Morency, Rada Mihalcea, and Payal Doshi. multimodalcooperationviasample-levelmodalityvaluation.
Towards multimodal sentiment analysis: Harvesting opin- InCVPR,pages27338–27347,2024. 3
ionsfromtheweb. InICMI,pages169–176,2011. 2 [51] YakeWei,SiweiLi,RuoxuanFeng,andDiHu. Diagnosing
[36] XiaokangPeng,YakeWei,AndongDeng,DongWang,and andre-learningforbalancedmultimodallearning. InECCV,
DiHu.Balancedmultimodallearningviaon-the-flygradient pages71–86.Springer,2025. 2,3
modulation. InCVPR,pages8238–8247,2022. 2,3 [52] JenniferWilliams,StevenKleinegesse,RamonaComanescu,
[37] JeffreyPennington,RichardSocher,andChristopherDMan- andOanaRadu.Recognizingemotionsinvideousingmulti-
ning. Glove: Global vectors for word representation. In modaldnnfeaturefusion. InChallenge-HML,pages11–19,
EMNLP,pages1532–1543,2014. 6 2018. 6
[38] SintijaPetrovica,AllaAnohina-Naumeca,andHazimKemal [53] XinyuXie,YawenCui,TaoTan,XubinZheng,andZitong
Ekenel. Emotionrecognitioninaffectivetutoringsystems: Yu. Fusionmamba: Dynamicfeatureenhancementformul-
Collectionofground-truthdata.ProcediaComputerScience, timodalimagefusionwithmamba. VisualIntelligence,2(1):
104:437–444,2017. 1 37,2024. 2
[39] HaiPham,PaulPuLiang,ThomasManzini,Louis-Philippe [54] Yingjia Xu, Mengxia Wu, Zixin Guo, Min Cao, Mang Ye,
Morency,andBarnaba´sPo´czos.Foundintranslation:Learn- and Jorma Laaksonen. Efficient text-to-video retrieval via
ing robust joint representations by cyclic translations be- multi-modalmulti-taggerderivedpre-screening. VisualIn-
tweenmodalities. InAAAI,pages6892–6899,2019. 6 telligence,3(1):1–13,2025. 1
[40] Soujanya Poria, Devamanyu Hazarika, Navonil Majumder, [55] DingkangYang,ShuaiHuang,HaopengKuang,YangtaoDu,
andRadaMihalcea. Beneaththetipoftheiceberg: Current andLihuaZhang. Disentangledrepresentationlearningfor
challengesandnewdirectionsinsentimentanalysisresearch. multimodalemotionrecognition. InACMMM,pages1642–
pages108–132.IEEE,2020. 1 1651,2022. 2
[41] Wasifur Rahman, Md Kamrul Hasan, Sangwu Lee, Amir [56] Dingkang Yang, Zhaoyu Chen, Yuzheng Wang, Shunli
Zadeh,ChengfengMao,Louis-PhilippeMorency,andEhsan Wang, Mingcheng Li, Siao Liu, Xiao Zhao, Shuai Huang,
Hoque. Integrating multimodal information in large pre- ZhiyanDong,PengZhai,etal.Contextde-confoundedemo-
trainedtransformers.InACL,page2359.NIHPublicAccess, tionrecognition. InCVPR,pages19005–19015,2023. 2
2020. 6 [57] Qu Yang, Mang Ye, and Dacheng Tao. Synergy of sight
[42] NoamShazeer,AzaliaMirhoseini,KrzysztofMaziarz,Andy andsemantics: visualintentionunderstandingwithclip. In
Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outra- ECCV,pages144–160.Springer,2024. 2
geouslylargeneuralnetworks: Thesparsely-gatedmixture- [58] Qu Yang, Qinghongya Shi, Tongxin Wang, and Mang Ye.
of-expertslayer. arXivpreprintarXiv:1701.06538,2017. 3 Uncertainmultimodalintentionandemotionunderstanding
[43] KailiSun,ZhiwenXie,MangYe,andHuyinZhang.Contex- inthewild. InCVPR,2025. 2
tualaugmentedglobalcontrastformultimodalintentrecog- [59] Mang Ye, Jianbing Shen, Gaojie Lin, Tao Xiang, Ling
nition. InCVPR,pages26963–26973,2024. 2,6 Shao, and Steven CH Hoi. Deep learning for person re-
[44] Yao-HungHubertTsai, ShaojieBai, PaulPuLiang, JZico identification: Asurveyandoutlook. IEEEtransactionson
Kolter,Louis-PhilippeMorency,andRuslanSalakhutdinov. patternanalysisandmachineintelligence,44(6):2872–2893,
Multimodaltransformerforunalignedmultimodallanguage 2021. 1
sequences. InACL,2019. 2,3,6 [60] WenmengYu,HuaXu,ZiqiYuan,andJieleWu. Learning
[45] Yao-HungHubertTsai,PaulPuLiang,AmirZadeh,Louis- modality-specificrepresentationswithself-supervisedmulti-
PhilippeMorency,andRuslanSalakhutdinov. Learningfac- task learning for multimodal sentiment analysis. In AAAI,
torizedmultimodalrepresentations. InICLR,2019. 6 pages10790–10797,2021. 6
14323
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore. Restrictions apply.

[61] SukwonYun, InyoungChoi, JiePeng, YangfanWu, Jingx-
uan Bao, Qiyiwen Zhang, Jiayi Xin, Qi Long, and Tian-
long Chen. Flex-moe: Modeling arbitrary modality com-
binationviatheflexiblemixture-of-experts. arXivpreprint
arXiv:2410.08245,2024. 3
[62] AmirZadeh,RowanZellers,EliPincus,andLouis-Philippe
Morency.Multimodalsentimentintensityanalysisinvideos:
Facialgesturesandverbalmessages. IEEEIntelligentSys-
tems,31(6):82–88,2016. 2,5
[63] AmirZadeh,MinghaiChen,SoujanyaPoria,ErikCambria,
andLouis-PhilippeMorency.Tensorfusionnetworkformul-
timodalsentimentanalysis. InEMNLP,2017. 2,6
[64] Amir Zadeh, Paul Pu Liang, Navonil Mazumder, Soujanya
Poria,ErikCambria,andLouis-PhilippeMorency. Memory
fusionnetworkformulti-viewsequentiallearning. InAAAI,
2018. 6
[65] AmirAliBagherZadeh,PaulPuLiang,SoujanyaPoria,Erik
Cambria, and Louis-Philippe Morency. Multimodal lan-
guage analysis in the wild: Cmu-mosei dataset and inter-
pretabledynamicfusiongraph. InACL,pages2236–2246,
2018. 2,5,6
[66] Hanlei Zhang, Hua Xu, Xin Wang, Qianrui Zhou, Shaojie
Zhao, andJiayanTeng. Mintrec: Anewdatasetformulti-
modal intent recognition. In ACM MM, pages 1688–1697,
2022. 2,5,6
[67] SitaoZhang,YimuPan,andJamesZWang. Learningemo-
tionrepresentationsfromverbalandnonverbalcommunica-
tion. InCVPR,pages18993–19004,2023. 2
[68] XueliangZhao,MingyangWang,YingchunTan,andXianjie
Wang. Tgmoe: Atextguidedmixture-of-expertsmodelfor
multimodalsentimentanalysis. IJACSA,15(8),2024. 3
[69] LinanZhu,ZhechaoZhu,ChenweiZhang,YifeiXu,andXi-
angjieKong.Multimodalsentimentanalysisbasedonfusion
methods: Asurvey. InformationFusion,95:306–325,2023.
2
[70] Xingkui Zhu, Yiran Guan, Dingkang Liang, Yuchao Chen,
Yuliang Liu, and Xiang Bai. Moe jetpack: From dense
checkpointstoadaptivemixtureofexpertsforvisiontasks.
arXivpreprintarXiv:2406.04801,2024. 3
[71] Yun Zhu, Nevan Wichers, Chu-Cheng Lin, Xinyi Wang,
Tianlong Chen, Lei Shu, Han Lu, Canoee Liu, Liangchen
Luo,JindongChen,etal. Sira: Sparsemixtureoflowrank
adaptation. arXivpreprintarXiv:2311.09179,2023. 3
14324
Authorized licensed use limited to: Shanghai Univ of Intl Business & Economics. Downloaded on November 19,2026 at 06:55:59 UTC from IEEE Xplore. Restrictions apply.