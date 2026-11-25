|     | ConSensus:     |     |             | Multi-Agent    |                | Collaboration       |                      | for           | Multimodal                    |     | Sensing         |     |     |
| --- | -------------- | --- | ----------- | -------------- | -------------- | ------------------- | -------------------- | ------------- | ----------------------------- | --- | --------------- | --- | --- |
|     |                |     |             | HyungjunYoon1* |                | MohammadMalekzadeh2 |                      |               |                               |     |                 |     |     |
|     |                |     | Sung-JuLee1 |                |                | FahimKawsar2,3      |                      | LorenaQendro2 |                               |     |                 |     |     |
|     |                |     | 1KAIST      |                | 2NokiaBellLabs |                     | 3UniversityofGlasgow |               |                               |     |                 |     |     |
|     |                |     | Abstract    |                |                |                     |                      |               | What is the current activity? |     |                 |     |     |
|     |                |     |             |                |                |                     |                      |               | ModalityAgents                |     | Semantic Fusion |     |     |
|     | Large language |     | models      | (LLMs)         | are            | increas-            |                      |               |                               |     |                 |     |     |
Agent
|     |     |     |     |     |     |     |     |     | IMU S t an | d in g  +   h a n d |     |     | Hybrid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---------- | ------------------- | --- | --- | ------ |
inglygroundedinsensordatatoperceiveand m o tio n  →   c o o k i ng
FusionAgent
reasonabouthumanphysiologyandthephys-
|     |             |          |     |            |              |     |     |     | EEG Focused attention |     |     |     |     |
| --- | ----------- | -------- | --- | ---------- | ------------ | --- | --- | --- | --------------------- | --- | --- | --- | --- |
|     | ical world. | However, |     | accurately | interpreting |     |     |     | → reading             |     |     |     |     |
Nearby stove
|     | heterogeneousmultimodalsensordataremains |     |     |     |     |     |     |     | TEMP |     |     |     |     |
| --- | ---------------------------------------- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | --- | --- | --- |
→ cooking
|     | a fundamental |     | challenge. | We  | show | that a |     |     |     |     |     |     |     |
| --- | ------------- | --- | ---------- | --- | ---- | ------ | --- | --- | --- | --- | --- | --- | --- |
Stirring something
|     | single monolithic |     | LLM | often | fails to | reason |     |     | EMG → cooking |     |     |     |     |
| --- | ----------------- | --- | --- | ----- | -------- | ------ | --- | --- | ------------- | --- | --- | --- | --- |
Statistical
|     | coherently | across | modalities, |     | leading | to in- |     |     |     |     | FusionAgent |     |     |
| --- | ---------- | ------ | ----------- | --- | ------- | ------ | --- | --- | --- | --- | ----------- | --- | --- |
completeinterpretationsandprior-knowledge
Cooking. Multiple sensors
LLM
bias. WeintroduceConSensus,atraining-free indicate food preparation.
|     | multi-agent | collaboration |     | framework |     | that de- |     |     |     |     |     |     |     |
| --- | ----------- | ------------- | --- | --------- | --- | -------- | --- | --- | --- | --- | --- | --- | --- |
composes multimodal sensing tasks into spe- Figure 1: Illustration of ConSensus. Modality-aware
cialized,modality-awareagents. Toaggregate agents provide specialized interpretations aggregated
agent-levelinterpretations,weproposeahybrid viahybridfusionformultimodalsensing.
fusionmechanismthatbalancessemanticaggre-
gation, whichenablescross-modalreasoning teractions (Driess et al., 2023) and health moni-
andcontextualunderstanding,withstatistical
|     |     |     |     |     |     |     | toring | (Kim | et al., 2024). | This | requires |     | LLMs |
| --- | --- | --- | --- | --- | --- | --- | ------ | ---- | -------------- | ---- | -------- | --- | ---- |
consensus,whichprovidesrobustnessthrough
|     |           |        |             |     |       |          | to be   | systematically | grounded |     | in sensor   | data | that    |
| --- | --------- | ------ | ----------- | --- | ----- | -------- | ------- | -------------- | -------- | --- | ----------- | ---- | ------- |
|     | agreement | across | modalities. |     | While | each ap- |         |                |          |     |             |      |         |
|     |           |        |             |     |       |          | encodes | underlying     | motions, |     | biosignals, |      | and en- |
proachhascomplementaryfailuremodes,their
|     |     |     |     |     |     |     | vironmental |     | measurements. |     | Recent | studies | have |
| --- | --- | --- | --- | --- | --- | --- | ----------- | --- | ------------- | --- | ------ | ------- | ---- |
combinationenablesreliableinferenceunder
sensor noise and missing data. We evalu- explored diverse grounding strategies, including
transformingrawsignalsintodescriptiveorvisual
|     | ate ConSensus |     | on five | diverse | multimodal |     |     |     |     |     |     |     |     |
| --- | ------------- | --- | ------- | ------- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
sensing benchmarks, demonstrating an aver- prompts (Liu et al., 2023; Yoon et al., 2024) and
age accuracy improvement of 7.1% over the jointlyaligninglearnedsensorencoderswithLLM
single-agentbaseline.Furthermore,ConSensus representations(Zhangetal.,2025b). Incontrast
matchesorexceedstheperformanceofiterative
totraditionaldeeplearningforsensing(Raduetal.,
multi-agentdebatemethodswhileachievinga
2018), integrationwithLLMsenablestheresolu-
|     | 12.7 reductioninaveragefusiontokencost |     |     |     |     |     |     |     |     |     |     |     |     |
| --- | -------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
×
throughasingle-roundhybridfusionprotocol, tion of diverse sensing tasks in an interpretable,
training-freemannerbyutilizingthemodels’inter-
yieldingarobustandefficientsolutionforreal-
|     | world multimodal |     | sensing | tasks. | The | source | nalworldknowledge. |     |     |     |     |     |     |
| --- | ---------------- | --- | ------- | ------ | --- | ------ | ------------------ | --- | --- | --- | --- | --- | --- |
codeisavailableathttps://github.com/n
Physicalandphysiologicaltasksareinherently
okia/multi-agent-collaboration-for-m
|     |     |     |     |     |     |     | multimodal, |     | with distinct | and | complementary |     | as- |
| --- | --- | --- | --- | --- | --- | --- | ----------- | --- | ------------- | --- | ------------- | --- | --- |
ultimodal-sensing.
|     |     |     |     |     |     |     | pects   | captured | by heterogeneous |            |     | sensors | (Radu |
| --- | --- | --- | --- | --- | --- | --- | ------- | -------- | ---------------- | ---------- | --- | ------- | ----- |
|     |     |     |     |     |     |     | et al., | 2018).   | As a result,     | multimodal |     | sensing | is    |
1 Introduction
crucialforcombiningcomplementaryinformation
Large language models (LLMs) are being ex- acrossmodalities. Itbecomesparticularlyimpor-
tended beyond text to perceive and reason about tant in real-world settings where individual sen-
the physical world and human physiology, moti- sors might be unreliable or missing. However,
| vated | by emerging |     | applications |     | in embodied | in- |                |     |                   |     |           |           |        |
| ----- | ----------- | --- | ------------ | --- | ----------- | --- | -------------- | --- | ----------------- | --- | --------- | --------- | ------ |
|       |             |     |              |     |             |     | this necessity |     | introduces        | the | challenge | of        | sensor |
|       |             |     |              |     |             |     | fusion:        | how | to systematically |     | integrate | heteroge- |        |
*Workdoneduringtheauthor’sinternshipatNokiaBell
Labs.Email:hyungjun.yoon@kaist.ac.kr. neousmodalitiesintoacoherentdecisionprocess.
32950
FindingsoftheAssociationforComputationalLinguistics:ACL2026,pages32950–32969
July2-7,2026©2026AssociationforComputationalLinguistics

Low Cost
High
performance
theircomplementarystrengthsandfailuremodes.
Basedontheseinsights,wepresentConSensus,
a training-free multi-agent framework for multi-
modalsensing. WedefinemodalityagentsasLLM
instancesthatoperateundermodality-specificroles
andgenerateindependentsemanticinterpretations
of the same task. To aggregate these interpreta-
tionsintoafinaldecision,weproposeaprincipled
hybridfusionstrategy. Asemanticfusionagentper-
formsreasoning-levelaggregationtointegratethe
Figure2:ConSensus(top-left)achieveshigheraccuracy
semanticoutputsofmodalityagentsandproduce
(y-axis)atlowercost(x-axis)comparedtobaselines.
aninitialprediction,whileastatisticalfusionagent
anchors its decision to a majority-voted outcome
DespitegrowinginterestinmultimodalLLMs, it acrossmodalityagents,providingcomplementary
remains unclear how LLMs should reason over perspectiveagainstprior-drivensemanticbias. A
sensor-specificrepresentationsandaggregatetheir final hybrid fusion agent is instructed to jointly
semanticinterpretations. observethesemanticandstatisticalfusionoutputs
To address the challenge, we leverage multi- toproducethefinalpredictionasacoordinatorrole.
agentcollaborationasamechanismfordecompos- WeevaluateConSensusacrossfivediversemul-
ingmultimodalreasoning. Recentstudieshaveas- timodal sensing tasks, covering a broad range of
signedspecializedrolestomultipleLLMinstances heterogeneous sensor modalities. Experimental
togeneratediversereasoningpathsforsolvingcom- results demonstrate that ConSensus consistently
plextasks(Lietal.,2023). However,existingmulti- achieves a 7.1% accuracy improvement over the
agentframeworksprimarilyfocusondiversifying single-agent baseline. Ablation studies further
textual reasoning, and do not address the unique showthattheproposedhybridfusionmechanism
challenges introduced by heterogeneous sensors effectivelynavigatesthetrade-offbetweenseman-
withasymmetricreliability. Inthiswork,wepro- tic and statistical fusion, adaptively favoring the
poseamulti-agentframeworkformultimodalsens- more reliable reasoning path under varying sen-
ing that explicitly encourages modality-specific sorconditions. Comparedtostate-of-the-artmulti-
agents to produce distinct reasoning trajectories agentdebatebaselinesappliedtothesamemodality
andintegratestheirsemanticinterpretationsviaa agents, ConSensus matches or outperforms accu-
structuredcollaborationprotocol. racywhilereducingaveragefusiontokencostby
Our design is guided by three empirically 12.7 (Figure2). Thisefficiencydirectlyfollows
×
groundedobservations. First,weobservethatasin- fromourarchitecturaldesign: whileexistingmulti-
gleLLMstrugglestojointlygrounditsreasoning agent frameworks depend on costly iterative de-
acrossallmodalities,oftenproducingincomplete batestorefinepredictions,ConSensusemploysa
interpretationswhenfacedwithheterogeneoussen- single-round, structured fusion protocol, achiev-
sor inputs. This limitation motivates partitioning ingsubstantiallylowerinferenceoverheadwithout
agentsbymodality,therebyencouragingindepen- sacrificingaccuracy.
dent and complementary reasoning paths. Sec- Ourprimarycontributionsareasfollows:
ond,duringmodalityfusion,LLM-basedsemantic • We propose ConSensus, the first multi-agent
aggregationexhibitspronouncedprior-knowledge framework for multimodal sensing that decom-
bias, in which errors from particular modalities posesheterogeneoussensorinputsintospecial-
are disproportionately amplified and propagated ized, modality-aware agents. ConSensus oper-
to the final decision. Third, although statistical ateswithoutadditionaltraining,enablingdirect
aggregation mechanisms such as majority voting deploymentacrossdiversetasks.
canmitigatesemanticbias,theybreakdowninre- • Wepresentahybridfusionstrategythatbalances
alisticsensingsettings,wheremissingorunreliable thetrade-offbetweensemanticaggregationand
sensorinputscandistortvotingoutcomes. Taken statisticalconsensusundersensoruncertainty.
together,theseobservationsexposeafundamental • WeevaluateConSensusacrossfivediversemulti-
trade-off between semantic and statistical fusion, modalsensingtasks,demonstratinganaccuracy
motivatingacollaborationprotocolthatbalances gainof7.1%overthesingle-agentbaseline.
32951

Ground truth: amusement Ground truth: amusement Ground truth: amusement (missing)
User: Given the following sensor features, (after observing {ECG features}) ACC agent: … is ECG agent: … is
predict the emotional state from [baseline, ECG agent: Features show a very low baseline. stress.
stress, amusement]. high-frequency (HF) HRV component
Accelerometer: {ACC features} (3.02e-03) and a very high low-frequency to EMG agent: … is EDA agent: … is
ECG: {ECG features} HF ratio (15.22), indicating stress. stress. amusement.
EMG: {EMG features}
EDA: {EDA features} ACC agent: … is EMG agent: … is TEMP agent: … is RESP agent: … is
Temperature: {TEMP features} amusement. amusement. amusement. stress.
Respiration: {RESP features} … EDA agent: … is TEMP agent: … is àMajority Voting: stress
amusement. amusement.
Assistant: The heart-rateis elevated Judge agent:The ECG and respiration
(≈75 bpm) compared to baseline. EDA … features appear unreliable. In contrast, the
dynamic range(0.12) less than amusement. EDA modality provides robust evidence, and
Respiratory stretchis markedly increased Judge agent: The most important modality the temperature features show consistent
(≈18 s), indicating stress-hyperventilation. is ECG. With its very low HF HRV indicators. Based on these signals, the
Overall, the pattern aligns best with stress. component, theanswer isstress. predicted emotional state is amusement.
(a)Single-agentinference. (b)Modalityagentswithajudgeagent. (c)Datawith30%missingmodalities.
Figure3: ExamplesofLLM-basedmultimodalsensingonWESAD(Schmidtetal.,2018)usinggpt-oss-20B.
• We show that our single-round fusion protocol overlooked, resultinginanincomplete reasoning
matches or outperforms state-of-the-art multi- processand,ultimately,anincorrectprediction. We
agent debatemethods whileachieving a12.7 attributethisfailuretocontextoverloadandmodal-
×
reductioninfusiontokencost,substantiallyim- itydominancewithinasingleagent,wheresubtle
provinginferenceefficiencyandscalability. but critical modality-specific evidence is overrid-
denbysalientprominentsignals.
2 BackgroundandMotivation
Observation1: Asingleagentoftenproduces
2.1 ProblemFormulation
an incomplete cross-modal interpretation in
Weaddressthemultimodalsensingtask,inwhich multimodalsensingtasks.
LLMsareleveragedastraining-freereasoningen-
ginesacrossdiversetaskstoproducesemantically To ensure completeness, we decompose mul-
interpretableoutputs. Amultimodalsensingtask timodal interpretation into modality agents, each
requiresintegratingheterogeneoussensormodali- of which follows an independent reasoning path
tiestoproduceasingle,coherentinference. conditioned on a specific sensor modality (m ).
i
Formally,givenN modalitieswithinputsM = This decomposition produces multiple semantic
m 1 ,m 2 ,...,m N and a task description T, the interpretationsforthesametask,whichmustsubse-
{ }
objectiveistopredictanoutputy thatsolves quentlybeaggregatedintoasingledecision. Com-
∈ Y
the task by jointly reasoning over all available monaggregationstrategiesinclude(i)employing
modalities. In this work, each modality input m i an additional judge agent (Liang et al., 2024) to
isrepresentedusingstandard,hand-craftedsensor synthesizeafinaldecisionfromallagentoutputs,
features(e.g.,summarystatisticssuchasmeanand or (ii) applying majority voting (Du et al., 2024)
std), while noting that our formulation is agnos- overindividualpredictions.
tictothespecificinputrepresentationandcanbe However,wefindthatthejudgeagentoftenre-
readilyextendedtoalternativeformssuchasraw liesonpriordomainknowledgetodisproportion-
signals,images,orlearnedembeddings(Liuetal., ately weight certain modalities (e.g., privileging
2023;Yoonetal.,2024;Zhangetal.,2025b). clinically salient signals such as ECG), leading
to incorrect decisions when those modalities are
2.2 MotivatingExamples
unreliable(Figure3b). Inreal-worlddeployments,
A straightforward instantiation is to present all sensorsignalsoftendeviatefromcanonicalpatterns
modality features (M) jointly to a single LLM due to device-specific characteristics or environ-
agent together with the task description T. Fig- mental noise. While complementary modalities
ure 3a illustrates an affective state inference task withconsistentevidencecanmitigatesuchnoise,
posedtoasingleagentusingmultiplesensormodal- theLLM’sknowledgebiasfrequentlycauseserror
ities (Schmidt et al., 2018). While the agent gen- propagation;incorrectassumptionsassociatedwith
erates plausible interpretations for some modal- aperceived“important”modalityoverridecorrect
ities, evidence from other sensors is frequently evidencefromothermodalities.
32952

Modality Agents
Multimodal Sensing
Reason: …
| Acc |     |     |     | Acc Agent |     |     |     |     | Majority |     |     |     |     |
| --- | --- | --- | --- | --------- | --- | --- | --- | --- | -------- | --- | --- | --- | --- |
Ans: stress
Voting
Reason: …
| ECG |     |     |     | ECG Agent |     |     |     |     | Ans: stress |     |     |     |     |
| --- | --- | --- | --- | --------- | --- | --- | --- | --- | ----------- | --- | --- | --- | --- |
Ans: stress
| Resp |     |     |     | Resp Agent |     | Reason: …      |     |     | Fixed  |     |     |     |     |
| ---- | --- | --- | --- | ---------- | --- | -------------- | --- | --- | ------ | --- | --- | --- | --- |
|      |     |     |     |            |     | Ans: amusement |     |     | answer |     |     |     |     |
Fusion Agents
⋯
Task “What is the  Semantic Fusion Agent Statistical Fusion Agent
emotional state?”
|     |     |     |     |     |     | Hybrid FusionAgent |     |     |     | Final reason: … |     |     |     |
| --- | --- | --- | --- | --- | --- | ------------------ | --- | --- | --- | --------------- | --- | --- | --- |
Final ans: stress
Figure4:OverviewofConSensus:(i)Modalityagentsgeneratespecializedper-sensorinterpretations;(ii)asemantic
fusionagentaggregatescross-modalreasoning;(iii)astatisticalfusionagentprovidesanoutputthatanchorsthe
reasoningtothemajority;and(iv)ahybridfusionagentreconcilesbothoutputstoyieldthefinaldecision.
|               |     |                         |     |     |     | agent reasoning |     | suffers |     | from | incomplete |     | cross- |
| ------------- | --- | ----------------------- | --- | --- | --- | --------------- | --- | ------- | --- | ---- | ---------- | --- | ------ |
| Observation2: |     | AnLLM-basedjudgeisprone |     |     |     |                 |     |         |     |      |            |     |        |
to knowledge bias, whereby prior domain modalinterpretation(Observation1),semanticag-
gregationisvulnerabletoknowledgebias(Observa-
knowledgecanmisleadconsensusevenwhen
tion2),andstatisticalaggregationisfragileunder
robustevidenceexistsinothermodalities.
|     |     |     |     |     |     | sensor failures |     | (Observation |     | 3). | These | observa- |     |
| --- | --- | --- | --- | --- | --- | --------------- | --- | ------------ | --- | --- | ----- | -------- | --- |
Anaturalapproachtomitigatingknowledgebias
tionsjointlyexposeafundamentaltensionbetween
is majority voting, which relies on statistical ag- semantic-levelandstatisticalaggregation.
gregationratherthansemanticreasoningorprior
| knowledge. | Majorityvotingisasimpleandwidely |     |     |     |     | 3 Method |     |     |     |     |     |     |     |
| ---------- | -------------------------------- | --- | --- | --- | --- | -------- | --- | --- | --- | --- | --- | --- | --- |
usedformoflatefusionthatcanbeeffectivewhen
|                  |            |                               |          |     |         | We introduce   |     | ConSensus, |        |     | a training-free |     |      |
| ---------------- | ---------- | ----------------------------- | -------- | --- | ------- | -------------- | --- | ---------- | ------ | --- | --------------- | --- | ---- |
| multiple         | modalities | provide                       | reliable | and | comple- |                |     |            |        |     |                 |     |      |
|                  |            |                               |          |     |         | Conversational |     | Sensor     | Fusion |     | framework       |     | that |
| mentaryevidence. |            | Fromthisperspective,aggregat- |          |     |         |                |     |            |        |     |                 |     |      |
performsmultimodalsensingviastructured,role-
ingmodality-levelpredictionsthroughagreement
|     |     |     |     |     |     | specialized | multi-agent |     | collaboration |     |     | (Figure | 4). |
| --- | --- | --- | --- | --- | --- | ----------- | ----------- | --- | ------------- | --- | --- | ------- | --- |
offersapracticalwaytoimproverobustnessagainst
|     |     |     |     |     |     | ConSensus | comprises |     | four | defined | agent |     | roles: |
| --- | --- | --- | --- | --- | --- | --------- | --------- | --- | ---- | ------- | ----- | --- | ------ |
individualreasoningerrors.
|     |     |     |     |     |     | (i) modality | agents, |     | each | specialized |     | to a single |     |
| --- | --- | --- | --- | --- | --- | ------------ | ------- | --- | ---- | ----------- | --- | ----------- | --- |
Conversely,whenmodalityerrorsarecorrelated
|     |     |     |     |     |     | sensor | modality | and | responsible |     | for | producing |     |
| --- | --- | --- | --- | --- | --- | ------ | -------- | --- | ----------- | --- | --- | --------- | --- |
orsensorinputsarecorruptedormissing(i.e.,sen-
|     |     |     |     |     |     | task-relevant |     | semantic | interpretations; |     |     | (ii) | a se- |
| --- | --- | --- | --- | --- | --- | ------------- | --- | -------- | ---------------- | --- | --- | ---- | ----- |
sorfailure),whichiscommoninreal-worldsens-
manticfusionagentthatintegratesmodality-agent
ing(Duetal.,2020),majorityvotingcanfailcatas-
|     |     |     |     |     |     | outputs | into | a holistic | prediction |     | by  | reasoning |     |
| --- | --- | --- | --- | --- | --- | ------- | ---- | ---------- | ---------- | --- | --- | --------- | --- |
trophically. Figure3cillustratessuchafailurecase over cross-modal semantic evidence; (iii) a sta-
| under30%missingmodalities. |     |     | Sensorfailuresvio- |     |     |          |        |       |      |         |      |     |       |
| -------------------------- | --- | --- | ------------------ | --- | --- | -------- | ------ | ----- | ---- | ------- | ---- | --- | ----- |
|                            |     |     |                    |     |     | tistical | fusion | agent | that | reasons | over | a   | fixed |
latethecoreassumptionofmajorityvoting(Con-
predictionanchoredtoamajority-voteconsensus
| dorcet, | 1785) (i.e., | voter | reliability | and | indepen- |     |     |     |     |     |     |     |     |
| ------- | ------------ | ----- | ----------- | --- | -------- | --- | --- | --- | --- | --- | --- | --- | --- |
ofmodality-levelpredictions,providingrobustness
dence),causingstatisticalaggregationtoconverge
|        |              |            |     |              |     | against | prior-driven |       | knowledge |            | bias;   | and (iv) | a   |
| ------ | ------------ | ---------- | --- | ------------ | --- | ------- | ------------ | ----- | --------- | ---------- | ------- | -------- | --- |
| toward | an incorrect | consensus. |     | In contrast, | the |         |              |       |           |            |         |          |     |
|        |              |            |     |              |     | hybrid  | fusion       | agent | that      | arbitrates | between |          | the |
judgeagentidentifiesuncertaintycuestodiscount
outputsofthesemanticandstatisticalfusionagents.
unreliablereasoningandprioritizecomplementary Byexplicitlybalancingknowledge-groundedand
modalitiesthatprovideconsistentrationales.
consensus-groundedreasonings,thehybridfusion
agentproducesthefinalprediction.
| Observation |     | 3: Majority | voting | is prone | to  |                    |     |     |     |     |     |     |     |
| ----------- | --- | ----------- | ------ | -------- | --- | ------------------ | --- | --- | --- | --- | --- | --- | --- |
|             |     |             |        |          |     | 3.1 ModalityAgents |     |     |     |     |     |     |     |
sensorfailure,oftenproducingunreliablevotes
andfalseconsensusinmultimodalsensing.
|     |     |     |     |     |     | ConSensus          | instantiates |     | a   | set of | modality | agents |      |
| --- | --- | --- | --- | --- | --- | ------------------ | ------------ | --- | --- | ------ | -------- | ------ | ---- |
|     |     |     |     |     |     | Amod,Amod,...,Amod |              |     |     |        |          |        | Amod |
|     |     |     |     |     |     |                    |              |     | ,   | where  | each     | agent  |      |
|     |     |     |     |     |     | { 1                | 2            |     | N } |        |          |        | i    |
Together, observations 1–3 reveal complemen- is assigned to a single sensor modality m and is
i
taryfailuremodesinmultimodalreasoning: single- responsibleforproducingatask-relevantsemantic
32953

interpretationofthatmodalityunderthequeryT. plementary, data-driven perspective into the de-
Eachagentreceivesamodality-conditionedprompt cision process, allowing ConSensus to maintain
(m ,T)andoutputs(i)amodality-specificpredic- robustnessundersensorfailureviasemanticcoher-
i
tion yˆ and (ii) a rationale r that explicitly ence,whilesimultaneouslymitigatingknowledge
| i   | ∈ Y |     |     |     | i   |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
groundsthepredictioninevidence. Thismodular- biasbytakingaccountofstatisticalstability.
izationisolatesmodality-levelreasoning,reducing
| cross-modal | interference |     |     | within | the prompt | and | 4 Experiments |     |     |     |     |     |
| ----------- | ------------ | --- | --- | ------ | ---------- | --- | ------------- | --- | --- | --- | --- | --- |
preservingcomplementaryevidencethatmayoth-
4.1 Setup
erwisebedilutedunderjointprompting.
|     |     |     |     |     |     |     | Datasets. | We evaluate |     | ConSensus | across | five di- |
| --- | --- | --- | --- | --- | --- | --- | --------- | ----------- | --- | --------- | ------ | -------- |
3.2 FusionAgents verse multimodal sensing benchmarks, spanning
|     |     |     |     |     |     |     | both physiological |     | and | physical | activity | recogni- |
| --- | --- | --- | --- | --- | --- | --- | ------------------ | --- | --- | -------- | -------- | -------- |
Toreachafinalprediction,ConSensusaggregates
|     |     |     |     |     |     |     | tiontasks: | (i)WESAD(Schmidtetal.,2018)for |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ---------- | ------------------------------ | --- | --- | --- | --- |
N
| the outputs  | of  | the modality |     | agents,  |     | (yˆ,r i i )   | .         |                    |     |      |          |       |
| ------------ | --- | ------------ | --- | -------- | --- | ------------- | --------- | ------------------ | --- | ---- | -------- | ----- |
|              |     |              |     |          | {   | }i=1          | affective | state recognition; |     | (ii) | SleepEDF | (Kemp |
| As discussed |     | in Section   | 2,  | semantic |     | and statisti- |           |                    |     |      |          |       |
etal.,2000)forsleepstageclassification;(iii)Ac-
calaggregationparadigmsexhibitcomplementary
|           |     |          |         |        |     |            | tionSense | (DelPreto | et  | al., 2022) | for recognizing |     |
| --------- | --- | -------- | ------- | ------ | --- | ---------- | --------- | --------- | --- | ---------- | --------------- | --- |
| strengths | and | distinct | failure | modes. |     | To balance |           |           |     |            |                 |     |
fourcategoriesofkitchenactivities(e.g.,peeling,
thesetrade-offs,wedefineahybridfusionapproach
washing);(iv)MMFit(Strömbäcketal.,2020)for
comprisingthreefusionagents.
gymexerciserecognition;and(v)PAMAP2(Reiss
| Semantic             | Fusion | Agent |             | (Afuse). | It implements |         |               |       |     |       |                       |     |
| -------------------- | ------ | ----- | ----------- | -------- | ------------- | ------- | ------------- | ----- | --- | ----- | --------------------- | --- |
|                      |        |       |             | sem      |               |         | and Stricker, | 2012) | for | daily | activity recognition. |     |
| a knowledge-grounded |        |       | aggregation |          | that          | synthe- |               |       |     |       |                       |     |
Thedatasetscoverawiderangeof12distinctsen-
sizes semantic evidence across modality-agent sor modalities collected from different locations
| outputs          | (yˆ ,r          | ),...,(yˆ |            | ,r )        | usingtheLLM’s |            |                                              |     |        |      |                |      |
| ---------------- | --------------- | --------- | ---------- | ----------- | ------------- | ---------- | -------------------------------------------- | --- | ------ | ---- | -------------- | ---- |
|                  | 1               | 1         | N          | N           |               |            | anddevices(e.g.,smartphones,smartwatches,and |     |        |      |                |      |
|                  | {               |           |            | }           |               |            |                                              |     |        |      |                |      |
| prior knowledge. |                 | It        | represents | a           | semantic      | induc-     |                                              |     |        |      |                |      |
|                  |                 |           |            |             |               |            | earbuds).                                    | Raw | sensor | data | were processed | into |
| tive bias        | that emphasizes |           |            | cross-modal |               | coherence, |                                              |     |        |      |                |      |
standard,hand-craftedfeaturerepresentationsfol-
causalplausibility,andhigh-leveldomainknowl-
lowingestablishedprotocols(Schmidtetal.,2018;
edgewhenforminganaggregatedhypothesis.
|             |        |       |     |             |               |     | Xu et al.,                          | 2025). | We detail | the | sensor | modalities, |
| ----------- | ------ | ----- | --- | ----------- | ------------- | --- | ----------------------------------- | ------ | --------- | --- | ------ | ----------- |
| Statistical | Fusion | Agent |     | (Af u s e). | It implements |     |                                     |        |           |     |        |             |
|             |        |       |     | s ta t      |               |     | preprocessing,andsplitsinAppendixA. |        |           |     |        |             |
a consensus-grounded aggregation by anchoring Weemploytext-onlypromptsthatem-
Prompts.
itsreasoningtoafixedmajority-votedprediction
|      |        |     |     |        |            |      | bed extracted   | sensor | features                    |     | within a | structured |
| ---- | ------ | --- | --- | ------ | ---------- | ---- | --------------- | ------ | --------------------------- | --- | -------- | ---------- |
| yˆ = | argmax |     | N   | 1[yˆ = | c]. Rather | than |                 |        |                             |     |          |            |
| vote |        | c   | i=1 | i      |            |      | prompttemplate. |        | Eachpromptincludesadetailed |     |          |            |
∈Y
generatinganewprediction,itproducesarationale
|     |     |     | P   |     |     |     | descriptionofthetargettaskanddata,deriveddi- |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | -------------------------------------------- | --- | --- | --- | --- | --- |
thatjustifiesthisstatisticalconsensus,representing rectlyfromtheoriginaldatasetdocumentation. Fur-
acomplementaryinductivebiasthatprioritizesro-
thermore,weemploya1-shotin-contextlearning
bustnesstoindividualagenterrorsandsuppresses
strategy,providingonerepresentativeexampleper
prior-driven knowledge bias. In our framework, classtoenhancethemodelreasoning. Weprovide
majorityvotingisusedasasimplerepresentative
thepromptdetailsinAppendixF.
formofagreement-basedaggregation.
|        |        |       |     |          |     |         | Models      | and Metrics. |     | We      | use gpt-oss-20B |             |
| ------ | ------ | ----- | --- | -------- | --- | ------- | ----------- | ------------ | --- | ------- | --------------- | ----------- |
| Hybrid | Fusion | Agent |     | (Afuse). | We  | formal- |             |              |     |         |                 |             |
|        |        |       |     | hyb      |     |         | as the main | backbone     |     | (OpenAI | et              | al., 2025). |
ize hybrid fusion as an instance-wise arbitra- Moreover, we evaluate scale and architecture
tion between two complementary inductive bi- variations using gpt-oss-120B, Llama-3.1-8B-
| ases: | (yˆ ,r | )   | = Af | u s e( (yˆ | ,r  | ) N ) and |     |     |     |     |     |     |
| ----- | ------ | --- | ---- | ---------- | --- | --------- | --- | --- | --- | --- | --- | --- |
sem sem s e m i i i=1 Instruct (Grattafiori et al., 2024) and Llama-4-
|     |     |     |     | {   |     | }   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
(yˆ ,r ) = Af u s e( (yˆ ,r ) N ). The hybrid fu- Scout-17B-16E(MetaAI,2025).
| stat        | stat | s ta t | { i | i } i=1 |     |     |     |     |     |     | Weuseatemper- |     |
| ----------- | ---- | ------ | --- | ------- | --- | --- | --- | --- | --- | --- | ------------- | --- |
| sionagentAf | u    | s e    |     |         |     |     |     |     |     |     |               |     |
performsinstance-wisearbitration: atureof0toensuredeterministicandreproducible
h y b
|     | Af u s e |     |     |     |     |     |     |     |     |     |     |     |
| --- | -------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
(yˆ,r) = (yˆ ,r ),(yˆ ,r ) which se- outputs. Asthedatasetsareclass-balanced,weuse
|     | h y b | sem | sem | stat | stat |     |     |     |     |     |     |     |
| --- | ----- | --- | --- | ---- | ---- | --- | --- | --- | --- | --- | --- | --- |
lectsbetweentwocomplementaryaggregationhy-
|     |     |         |     |     |     |         | accuracyastheevaluationmetric. |     |     |     | Wereportmacro- |     |
| --- | --- | ------- | --- | --- | --- | ------- | ------------------------------ | --- | --- | --- | -------------- | --- |
|     |     | (cid:0) |     |     |     | (cid:1) |                                |     |     |     |                |     |
potheses grounded in (i) semantic reasoning and F1inAppendixB,whichshowstrendsconsistent
| (ii)statisticalconsensusasacoordinatorrole. |     |     |     |     |     |     | withaccuracy. |     |     |     |     |     |
| ------------------------------------------- | --- | --- | --- | --- | --- | --- | ------------- | --- | --- | --- | --- | --- |
Unlike prior methods that rely only on Baselines. We evaluate ConSensus against three
knowledge-grounded reasoning, the hybrid fu- representativebaselines: (i)Single-Agent,where
sion agent is additionally exposed to statistically allmodalityfeaturesareconcatenatedintoasingle
groundedreasoning. Thisdesignintroducesacom- prompt, (ii) Self-Consistency (SC) (Wang et al.,
32954

| Method |     |     | WESAD | SleepEDF |     | ActionSense | MMFit |     | PAMAP2 |     | Avg. |     |
| ------ | --- | --- | ----- | -------- | --- | ----------- | ----- | --- | ------ | --- | ---- | --- |
Single-agentbaselines
Single-Agent 0.793 0.033 0.519 0.031 0.577 0.032 0.819 0.022 0.551 0.027 0.652 0.027
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+Self-Consistency 0.786 0.035 0.541 0.031 0.555 0.031 0.862 0.019 0.547 0.027 0.658 0.027
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+Self-Refine 0.747 0.035 0.551 0.031 0.566 0.031 0.822 0.022 0.563 0.026 0.650 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Modalityagents+multi-agentdebatebaselines,requiring76Kadditionaltokenspersample
+Debate 0.873 0.027 0.548 0.032 0.609 0.031 0.984 0.007 0.561 0.028 0.715 0.028
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+MAD 0.847 0.029 0.562 0.031 0.613 0.031 0.960 0.011 0.589 0.026 0.714 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+CMD 0.840 0.030 0.578 0.031 0.589 0.034 0.962 0.011 0.539 0.025 0.702 0.025
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+ReConcile 0.880 0.027 0.571 0.030 0.640 0.031 0.964 0.011 0.579 0.026 0.727 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Modalityagents+fusionagents(ours),requiring6Kadditionaltokenspersample
+SemanticFusion 0.825 0.031 0.580 0.031 0.605 0.033 0.964 0.011 0.559 0.026 0.707 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+StatisticalFusion 0.927 0.021 0.592 0.032 0.597 0.033 0.960 0.011 0.534 0.026 0.722 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ConSensus 0.880 0.029 0.600 0.031 0.611 0.031 0.967 0.010 0.558 0.026 0.723 0.026
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Table 1: Comparison of ConSensus with baseline methods. Ablation results for the individual semantic and
statisticalfusionagentsarereportedforcomparison. Thebestandsecond-bestaccuraciesareboldandunderlined.
2023), which samples multiple reasoning paths reasoning capabilities of pre-trained LLMs, our
and selects the most consistent prediction (with methodbypassestheneedforlarge-scaledatacol-
temp= 0.7), and (iii) Self-Refine (SR) (Madaan lection and task-specific model training. Conse-
etal.,2023),whichiterativelygeneratesfeedback quently, we do not include traditional learning-
andrefinesaninitialresponse. ForSC,weusethree based sensor fusion methods (Radu et al., 2018)
LLMinstances,andforSR,weperformtworefine- as direct baselines, since they rely on supervised
mentstepstoensureacomparableinferencebudget training over substantial task-specific data. Nev-
withConSensus,whichinvolvestwointermediate ertheless, to contextualize performance against a
fusionstepspriortothefinalhybriddecision. supervisedreference,weprovideacomparisonin
AppendixD.
| To furtherevaluate |     |     | the effectiveness |     | of our hy- |     |     |     |     |     |     |     |
| ------------------ | --- | --- | ----------------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- |
bridfusiondesign,wecompareConSensusagainst
4.2 Results
| state-of-the-art |            | multi-agent | debate        | frameworks |           |                         |     |     |     |                    |     |     |
| ---------------- | ---------- | ----------- | ------------- | ---------- | --------- | ----------------------- | --- | --- | --- | ------------------ | --- | --- |
|                  |            |             |               |            |           | EffectofModalityAgents. |     |     |     | Wefirstevaluatethe |     |     |
| adapted          | to operate |             | over the same | set        | of modal- |                         |     |     |     |                    |     |     |
impactofmodalityagentsbycomparingConSen-
| ity agents: | (i) |     | (Du et | al., 2024), | where |     |     |     |     |     |     |     |
| ----------- | --- | --- | ------ | ----------- | ----- | --- | --- | --- | --- | --- | --- | --- |
Debate
|        |             |        |           |     |           | sus against | single-agent |     | reasoning |     | baselines. | As  |
| ------ | ----------- | ------ | --------- | --- | --------- | ----------- | ------------ | --- | --------- | --- | ---------- | --- |
| agents | iteratively | refine | responses | by  | observing |             |              |     |           |     |            |     |
showninTable1,ConSensusconsistentlyoutper-
theoutputsofotheragents,withthefinaldecision
formstheSingle-Agentbaselinebyanaverageac-
| determined     | by    | majority | voting;           | (ii) MAD | (Liang |                     |     |     |                        |     |     |     |
| -------------- | ----- | -------- | ----------------- | -------- | ------ | ------------------- | --- | --- | ---------------------- | --- | --- | --- |
|                |       |          |                   |          |        | curacymarginof7.1%. |     |     | Notably,evenwithouthy- |     |     |     |
| et al., 2024), | which |          | follows a similar | protocol | to     |                     |     |     |                        |     |     |     |
bridfusion,bothsemantic-onlyandstatistical-only
Debatebutemploysajudgeagenttosteerthefinal
|           |                 |     |             |             |         | fusion      | variants   | achieve | substantial       |        | performance   |     |
| --------- | --------------- | --- | ----------- | ----------- | ------- | ----------- | ---------- | ------- | ----------------- | ------ | ------------- | --- |
| decision; | (iii)           | CMD | (Wang et    | al., 2024), | where   |             |            |         |                   |        |               |     |
|           |                 |     |             |             |         | gains,      | indicating | that    | modality-specific |        | agent         | de- |
| agents    | are partitioned |     | into groups | (we         | use two |             |            |         |                   |        |               |     |
|           |                 |     |             |             |         | composition |            | alone   | yields            | strong | improvements. |     |
groups)suchthatagentswithineachgroupshare
|     |     |     |     |     |     | While | Self-Consistency |     | yields | only | marginal | im- |
| --- | --- | --- | --- | --- | --- | ----- | ---------------- | --- | ------ | ---- | -------- | --- |
fullresponses,whileonlypredictioncountsareex-
|     |     |     |     |     |     | provements(anaveragegainof0.6%), |     |     |     |     | itsperfor- |     |
| --- | --- | --- | --- | --- | --- | -------------------------------- | --- | --- | --- | --- | ---------- | --- |
changedacrossgroups;and(iv)ReConcile(Chen
manceremainssubstantiallybelowthatofConSen-
etal.,2024),whereagentsoutputanexplicitcon-
sus. Qualitativeanalysis(AppendixG)showsthat
| fidence                       | score | and arrive | at a            | final decision | via |                  |                  |           |            |         |                 |     |
| ----------------------------- | ----- | ---------- | --------------- | -------------- | --- | ---------------- | ---------------- | --------- | ---------- | ------- | --------------- | --- |
|                               |       |            |                 |                |     | the Single-Agent |                  | baseline  |            | often   | omits modality- |     |
| confidence-weightedvoting.    |       |            | AsSCandSR,wefix |                |     |                  |                  |           |            |         |                 |     |
|                               |       |            |                 |                |     | specific         | interpretations, |           | consistent |         | with Observa-   |     |
| thenumberofdebateroundstotwo. |       |            |                 | Weemphasize    |     |                  |                  |           |            |         |                 |     |
|                               |       |            |                 |                |     | tion 1.          | In contrast,     | ConSensus |            | ensures | complete        |     |
that,whilethesebaselinesaredesignedformulti-
modalitycoverage,resultinginmorereliableand
rounddebates,ConSensusperformsaggregationin
well-groundeddecisions.
asingleround,highlightingafundamentaldiffer-
|     |     |     |     |     |     | EffectofHybridFusion. |     |     | Table1furthercompares |     |     |     |
| --- | --- | --- | --- | --- | --- | --------------------- | --- | --- | --------------------- | --- | --- | --- |
enceinbothefficiencyandinteractionstructure.
ConSensuswithsemantic-onlyandstatistical-only
Importantly,ConSensusisatraining-freeframe- fusion variants. While statistical fusion outper-
work. By leveraging the world knowledge and forms semantic fusion by an average margin of
32955

100K
75K
50K
25K
0
Si n gl
e
e
l f
A
-
C g o e n n s t ist e S n e cy lf- R efi n e D e b at e M A D C M R D e C o n C c o il n e S e ns us
S
snekoT
fo
rebmuN
Initial interpretation
0.7
Additional refinement/aggregation
0.6
0.5
0.4
0.3
0 10 30 50 Missingness (%)
Figure 5: Average input tokens per inference across
datasets. Gray bars denote tokens required for initial
interpretation,andbluebarsdenoteaggregationorre-
finementtokens,segmentedbyrounds.
1.5%, the optimal fusion strategy varies substan-
tially across datasets. Semantic fusion performs
bestwhensensordataalignwellwithLLMprior
knowledge(e.g.,PAMAP2,2.5%),whereasstatis-
ticalfusiondominatesunderunexpectedornoisy
data characteristics (e.g., WESAD, 10.2%). This
isconsistentwithObservation2: inWESAD,the
semantic fusion agent frequently overweights in-
correctECG-derivedpredictionsduetoknowledge
bias, whereas majority voting aggregates correct
evidencefromsecondarymodalities.
Importantly,thehybridfusionagentresolvesthis
trade-off, achievingthehighestaverageaccuracy
acrossdatasets. OnSleepEDF,ActionSense, and
MMFit,thehybridagentsurpassesbothsemantic-
onlyandstatistical-onlyfusionagents. Thisdemon-
stratesthehybridagent’sabilitytofollowseman-
tic reasoning when it is reliable and to revert to
statisticalconsensuswhenknowledgebiaswould
otherwiseleadtoincorrectdecisions.
ComparisonwithMulti-AgentDebate. Wefur-
thercompareConSensuswithiterativemulti-agent
debate baselines built on the same set of modal-
ity agents. ConSensus achieves the highest accu-
racy among all baselines, with the exception of
ReConcile,whichattainscomparableperformance
(72.7%vs. 72.3%). Notably,alldebatebaselines
rely on multi-round interactions, incurring sub-
stantial token overhead. In contrast, ConSensus
achieves comparable or superior accuracy using
a single-round fusion protocol, resulting in up to
12.7 reductioninfusiontokenscomparedtothe
×
debatebaselines. Wefurtherevaluatenon-iterative
variants of the debate baselines in Appendix C,
ycaruccA
Single Agent
Statistical Fusion
Semantic Fusion
ConSensus
Figure6: Accuracyunderrandommodalityomission
at varying missingness levels. ConSensus maintains
higheraccuracybyadaptivelybalancingsemanticand
statisticalfusion.
showingthatConSensusconsistentlyoutperforms
debatebaselinesundersimilarnumberoftokens.
Token Efficiency. Figure 5 reports the average
tokenusageperinferenceacrossalldatasets. Gray
bars represent tokens consumed during initial in-
terpretation,includingsystempromptsandsensor
feature descriptions required to derive an initial
prediction. These costs remain consistent across
allmethods,asmodalityagentspartitionthesame
underlying sensory information rather than intro-
ducingadditionalcontent. Bluebarsrepresentto-
kens consumed by refinement, debate, or fusion
procedures. WhileReConcile,oneofthestrongest
baselines, requires 78.6K tokens for aggregation
per inference to achieve accuracy comparable to
ConSensus, ConSensus requires only 6K tokens.
Averagedacrossallmulti-agentdebatebaselines,
ConSensusreducesaggregationtokensby12.7 .
×
This result highlights the substantial token effi-
ciencyofConSensus,achievedthroughitssingle-
roundstructuredfusiondesign.
RobustnesstoSensorFailure. Wesimulatesen-
sor failure by randomly omitting 10%, 30%, and
50%of sensormodalities. Asshownin Figure6,
ConSensusmaintainsaconsistentperformancead-
vantage,outperformingtheSingle-Agentbaseline
by an average of 7.1%, 4.5%, 8.2%, 1.2% across
therespectivemissingnessratios.
We observe that the statistical fusion degrades
sharplyassensormissingnessincreases,collapsing
to41.4%at50%missingness. ThisconfirmsObser-
vation3: majorityvotingisfragilewhenanchored
toahighratioofunreliablevotes. Incontrast,se-
manticfusionexhibitsremarkableresilience,main-
taining 59.9% accuracy even in extreme failure
scenarios. Importantly,ConSensus’shybridfusion
dynamicallyprioritizesthesemanticreasoningas
32956

WE- Sleep Action MM- PA- while requiring fewer tokens (up to 13.1 ), indi-
| Method |     |         |           |      | Avg. |     |     |     | ×   |
| ------ | --- | ------- | --------- | ---- | ---- | --- | --- | --- | --- |
|        |     | SAD EDF | Sense Fit | MAP2 |      |     |     |     |     |
catingthatReConcile’sadvantagesarenotrobust
gpt-oss-120B
|     |     |     |     |     |     | across LLMs. | Notably, | on the small | Llama-3.1- |
| --- | --- | --- | --- | --- | --- | ------------ | -------- | ------------ | ---------- |
Singleagent
Single-Agent 0.807 0.580 0.564 0.730 0.592 0.654 8B-Instruct model, the Single-Agent baseline
Modalityagents
+ReConcile 0.887 0.588 0.604 0.980 0.636 0.739 performs poorly (29.3%), and ReConcile yields
+SemanticFusion 0.793 0.572 0.600 0.967 0.633 0.713 limitedimprovement(+8.6%),whereasConSensus
| +StatisticalFusion |     | 0.880 0.580 | 0.572 0.960 | 0.572 | 0.713 |     |     |     |     |
| ------------------ | --- | ----------- | ----------- | ----- | ----- | --- | --- | --- | --- |
ConSensus 0.833 0.572 0.584 0.967 0.611 0.713 achievesasubstantiallylargergain(+16.3%). This
Llama-3.1-8B-Instruct highlightsthestrongpotentialofConSensustoen-
| Singleagent    |     |             |             |       |       | hancemultimodalsensingcapabilitiesforsmaller, |     |                   |     |
| -------------- | --- | ----------- | ----------- | ----- | ----- | --------------------------------------------- | --- | ----------------- | --- |
| Single-Agent   |     | 0.493 0.292 | 0.288 0.167 | 0.225 | 0.293 |                                               |     |                   |     |
| Modalityagents |     |             |             |       |       | resource-constrainedLLMs.                     |     | Overall,ConSensus |     |
| +ReConcile     |     | 0.673 0.304 | 0.296 0.390 | 0.231 | 0.379 |                                               |     |                   |     |
+SemanticFusion 0.773 0.368 0.288 0.493 0.344 0.453 deliversconsistentperformancegainsacrossmodel
| +StatisticalFusion |     | 0.787 0.416 | 0.324 0.543 | 0.342 | 0.482 |     |     |     |     |
| ------------------ | --- | ----------- | ----------- | ----- | ----- | --- | --- | --- | --- |
familieswhilemaintaininghightokenefficiency.
| ConSensus |     | 0.780 0.368 | 0.296 0.487 | 0.347 | 0.456 |     |     |     |     |
| --------- | --- | ----------- | ----------- | ----- | ----- | --- | --- | --- | --- |
Llama-4-Scout-17B-16E
|     |     |     |     |     |     | 5 RelatedWork |     |     |     |
| --- | --- | --- | --- | --- | --- | ------------- | --- | --- | --- |
Singleagent
| Single-Agent    |     | 0.660 0.416 | 0.268 0.293 | 0.386 | 0.405 |                      |     |     |     |
| --------------- | --- | ----------- | ----------- | ----- | ----- | -------------------- | --- | --- | --- |
| Modalityagents  |     |             |             |       |       | 5.1 LLM-basedSensing |     |     |     |
| +ReConcile      |     | 0.853 0.556 | 0.572 0.877 | 0.497 | 0.671 |                      |     |     |     |
| +SemanticFusion |     | 0.833 0.536 | 0.588 0.900 | 0.525 | 0.676 |                      |     |     |     |
+StatisticalFusion 0.531 GroundingLLMswithsensordataenablesabroad
|     |     | 0.860 0.568 | 0.604 0.910 |     | 0.695 |     |     |     |     |
| --- | --- | ----------- | ----------- | --- | ----- | --- | --- | --- | --- |
ConSensus 0.860 0.548 0.592 0.903 0.542 0.689 spectrum of sensing tasks by leveraging world
knowledgeandsemanticreasoningtointerpretrich
Table2: PerformancecomparisonofSingle-Agentbase-
line, ReConcile, Semantic Fusion, Statistical Fusion, real-worldcontexts. Earlyworks(Xuetal.,2024;
andConSensusacrossfourLLMbackbones. Liu et al., 2023) demonstrated that LLMs can in-
terpretraworprocessedsensordatatosolvereal-
statisticalcertaintydrops. Consequently,ConSen- worldsensingproblems. Subsequentstudieshave
| sus outperforms |     | the statistical | fusion | by  | 9.1% at |     |     |     |     |
| --------------- | --- | --------------- | ------ | --- | ------- | --- | --- | --- | --- |
exploredbroaderreasoningcapabilitiesoversensor
30% and 18.4% at 50% missingness, effectively inputs (Ouyang and Srivastava, 2024) , conversa-
mitigatingcatastrophicdegradationbyselectively tional analysis over long-term sensor traces (Yu
followingthesemanticfusionagent.
|                 |     |         |            |     |        | etal.,2025). | Toimprovesensorunderstanding,re- |     |     |
| --------------- | --- | ------- | ---------- | --- | ------ | ------------ | -------------------------------- | --- | --- |
| We additionally |     | examine | robustness | to  | sensor |              |                                  |     |     |
centworksproposedtransformingsensordatainto
corruption in Appendix E by evaluating ConSen- visual representations (Yoon et al., 2024), align-
susunderadditivewhiteGaussiannoise(AWGN) ingLLMswithmodality-specificencoders(Imran
| at 10 dB SNR. | The | results | show broadly |     | similar |     |     |     |     |
| ------------- | --- | ------- | ------------ | --- | ------- | --- | --- | --- | --- |
etal.,2025),orpre-traininglarge-scalesensorlan-
performancetrendstothoseinthemainsetting,in- guagemodels(Zhangetal.,2025b;Langeretal.,
dicatingthatConSensusisrobusttobothmodality 2025; Chan et al., 2024). Additionally, agentic
missingnessandmoderatesignalperturbation. approacheshavebeenproposedtodecomposecom-
Effect of LLM. We evaluate ConSensus across plexsensoranalysisintomodularactionsorwork-
diverse open-sourced LLMs, including gpt-oss- flows(Shenetal.,2025;Heydarietal.,2025).
120B,Llama-3.1-8B-Instruct,andtheMixture- However,mostexistingstudiesfocusonsingle
of-Experts (MoE) based Llama-4-Scout-17B- orasmallnumberofsensormodalitiesanddonot
16E (109B total parameters). Table 2 compares explicitlyaddressthechallengesofheterogeneous
ConSensusagainsttheSingle-Agentbaseline,the sensors. DriveAgent(Houetal.,2025)extendsthis
best-performing debate baseline ReConcile, and directiontodrivingscenariosthroughamulti-agent
thesemanticandstatisticalfusionagents. frameworkwithspecializedagentsforperception,
|        |           |           |              |     |      | reasoning, | anddecisionmakingovermultimodal |     |     |
| ------ | --------- | --------- | ------------ | --- | ---- | ---------- | ------------------------------- | --- | --- |
| Across | all LLMs, | ConSensus | consistently |     | out- |            |                                 |     |     |
performs the Single-Agent baseline and exhibits sensorstreams. Inthiswork,weinsteadstudygen-
robusthybridfusionbehavior,effectivelybalancing eralmultimodalsensing,identifyingfundamental
challengesrelatedtodenseinputsandtheabsence
| semantic | and statistical |     | fusion results. |     | For gpt- |     |     |     |     |
| -------- | --------------- | --- | --------------- | --- | -------- | --- | --- | --- | --- |
oss-120B,semanticandstatisticalfusionachieve ofeffectivesemantic-levelfusionmechanisms,and
comparable performance, and ReConcile outper- proposeasolutiontoaddresstheselimitations.
formsConSensus,suggestingthatthepriorknowl-
|                |            |     |         |            |     | 5.2 Multi-AgentCollaboration |     |     |     |
| -------------- | ---------- | --- | ------- | ---------- | --- | ---------------------------- | --- | --- | --- |
| edge in larger | parameters |     | benefit | the fusion | and |                              |     |     |     |
further debates. In contrast, on Llama models, Multi-agent collaboration enables complex task
ConSensus consistently outperforms ReConcile execution by assigning specialized roles and co-
32957

ordinatinginteractionsamongmultipleagents(Li Promisingdirectionsincludeconfidence-weighted
et al., 2023; Hong et al., 2024). Prior work has voting, tool-augmented modality agents that es-
demonstratedtheeffectivenessofmulti-agentcol- timate signal quality through data processing
laboration in coding (Qian et al., 2024), scien- tools,andhistoricalreliabilitymodelingwhendata
tific research (Lu et al., 2024), and tool use (Wu streams are available. We leave these extensions
et al., 2024). Recent works employ multi-agent to future work and focus here on establishing a
debatemechanismstoimprovereasoningaccuracy general,training-andmodel-freehybridreasoning
byleveragingiterativedeliberationtoconvergeon protocolunderunknownuncertainty.
morerobustsolutions(Duetal.,2024;Liangetal.,
| 2024;Chenetal.,2024;Wangetal.,2024). |     |         |        |         |      | GAM-   | 7 Conclusion |     |     |     |     |     |
| ------------------------------------ | --- | ------- | ------ | ------- | ---- | ------ | ------------ | --- | --- | --- | --- | --- |
| Agent (Zhang                         |     | et al., | 2025a) | extends | this | direc- |              |     |     |     |     |     |
Weproposeamulti-agentcollaborationframework
tiontomultimodalvisualreasoningbyintroducing
|     |     |     |     |     |     |     | for multimodal |     | sensing | that | decomposes | sensing |
| --- | --- | --- | --- | --- | --- | --- | -------------- | --- | ------- | ---- | ---------- | ------- |
uncertainty-awarecontrolovermulti-rounddebate.
tasksintomodality-awareagents,enablingindepen-
Nevertheless,existingframeworksaredesignedfor
dentinterpretationofheterogeneoussensorstreams.
text-centricorvision-languagebenchmarks,rather
Ourhybridfusionmechanismnavigatesthetrade-
| than sensor-driven     |     |     | settings               | with | heterogeneous |     |                                         |          |     |             |     |             |
| ---------------------- | --- | --- | ---------------------- | ---- | ------------- | --- | --------------------------------------- | -------- | --- | ----------- | --- | ----------- |
|                        |     |     |                        |      |               |     | off between                             | semantic |     | aggregation | and | statistical |
| time-seriesmodalities. |     |     | Inthiswork,weextendthe |      |               |     |                                         |          |     |             |     |             |
|                        |     |     |                        |      |               |     | consensusofthemodality-specificoutputs. |          |     |             |     | While       |
scopeofmulti-agentcollaborationtomultimodal
|     |     |     |     |     |     |     | semantic | reasoning |     | remains | robust under | sensor |
| --- | --- | --- | --- | --- | --- | --- | -------- | --------- | --- | ------- | ------------ | ------ |
sensing by introducing a role-specialized frame- failures,thestatisticalanchormitigatestheknowl-
worktailoredtoheterogeneoussensorinputs.
|     |     |     |     |     |     |     | edge bias                              | often | observed |     | in LLM-based | judges      |
| --- | --- | --- | --- | --- | --- | --- | -------------------------------------- | ----- | -------- | --- | ------------ | ----------- |
|     |     |     |     |     |     |     | thatover-prioritizespecificmodalities. |       |          |     |              | Evaluations |
6 Discussion
acrossfivediversesensingbenchmarksconfirmthat
ConSensusoutperformsthesingle-agentbaseline
6.1 PracticalApplications
|                                      |           |     |           |             |           |         | by an average    |     | of 7.1%        | in accuracy. | Furthermore,     |             |
| ------------------------------------ | --------- | --- | --------- | ----------- | --------- | ------- | ---------------- | --- | -------------- | ------------ | ---------------- | ----------- |
| We present                           | ConSensus |     | as        | a practical | framework |         |                  |     |                |              |                  |             |
|                                      |           |     |           |             |           |         | by employing     |     | a single-round |              | hybrid           | fusion pro- |
| that can                             | be built  | on  | commodity | devices     |           | such as |                  |     |                |              |                  |             |
|                                      |           |     |           |             |           |         | tocol, ConSensus |     | achieves       |              | a 12.7 reduction | in          |
| smartphones,smartwatches,andearbuds. |           |     |           |             |           | Forex-  |                  |     |                |              | ×                |             |
fusiontokencostswhilematchingtheperformance
| ample, ConSensus |     | can | support | context-aware |     | as- |                                             |     |     |     |     |     |
| ---------------- | --- | --- | ------- | ------------- | --- | --- | ------------------------------------------- | --- | --- | --- | --- | --- |
|                  |     |     |         |               |     |     | ofstate-of-the-artmulti-agentdebatemethods. |     |     |     |     | In  |
sistancebyintegratingIMUfromsmartphonesand
|     |     |     |     |     |     |     | conclusion, | ConSensus |     | provides | a scalable, | effi- |
| --- | --- | --- | --- | --- | --- | --- | ----------- | --------- | --- | -------- | ----------- | ----- |
smartwatchestoinfersituations(e.g.,driving,be-
cient,androbustsolutionforgroundingLLMsin
ingintheoffice,stayingathome),andhealthmon-
thephysicalworld.
| itoring | by jointly | interpreting |     | ECG      | and         | PPG to |     |     |     |     |     |     |
| ------- | ---------- | ------------ | --- | -------- | ----------- | ------ | --- | --- | --- | --- | --- | --- |
| provide | early      | feedback     | on  | abnormal | conditions. |        |     |     |     |     |     |     |
Acknowledgments
| In these | scenarios, |     | synchronized |     | sensor | streams |     |     |     |     |     |     |
| -------- | ---------- | --- | ------------ | --- | ------ | ------- | --- | --- | --- | --- | --- | --- |
ThisworkispartiallysupportedbytheInstituteof
| can be | collected, | segmented |     | into | recent | sliding |     |     |     |     |     |     |
| ------ | ---------- | --------- | --- | ---- | ------ | ------- | --- | --- | --- | --- | --- | --- |
windows,andconvertedintostandardizedfeatures Information&communicationsTechnologyPlan-
ning&Evaluation(IITP)grantfundedbytheKorea
usingestablishedpreprocessingpipelines(Schmidt
|              |                                |     |     |     |     |     | government(MSIT)(No. |     |     | RS-2025-02263169,De- |     |     |
| ------------ | ------------------------------ | --- | --- | --- | --- | --- | -------------------- | --- | --- | -------------------- | --- | --- |
| etal.,2018). | Tofacilitatepracticaladoption, |     |     |     |     | Ap- |                      |     |     |                      |     |     |
pendix F provides task- and modality-agnostic tectionandPredictionofEmergingandUndiscov-
prompt configurations, allowing practitioners to eredVoicePhishing). Thisworkwasalsopartially
|                  |     |      |       |              |              |         | supported | by    | the National |        | Research | Foundation |
| ---------------- | --- | ---- | ----- | ------------ | ------------ | ------- | --------- | ----- | ------------ | ------ | -------- | ---------- |
| adapt ConSensus  |     | to   | new   | applications | by           | replac- |           |       |              |        |          |            |
|                  |     |      |       |              |              |         | of Korea  | (NRF) | grant        | funded | by the   | Korea gov- |
| ing placeholders |     | with | their | own task     | definitions, |         |           |       |              |        |          |            |
modalitydescriptions,andsensormetadata. ernment (MSIT) (RS-2024-00337007). ※ MSIT:
MinistryofScienceandICT.
6.2 Uncertainty-AwareFusion
Limitations
| ConSensus | addresses |     | sensor | uncertainty |     | implic- |     |     |     |     |     |     |
| --------- | --------- | --- | ------ | ----------- | --- | ------- | --- | --- | --- | --- | --- | --- |
itlythroughsemanticinterpretationandstatistical The scale of our experiments was constrained by
agreement. Thisenablesarbitrationwithoutrequir- thecomputationalcostsassociatedwithmultimodal
ing additional supervision or external reliability sensingandmulti-agentcollaboration. Inparticular,
models. Atthesametime,explicitreliability-aware processingheterogeneoussensorfeaturesthrough
fusion could further improve performance by in- role-specifiedmulti-agentcollaborationincursnon-
corporating reliability signals as fusion weights. trivial inference overhead. To prioritize breadth
32958

ofevaluationacrossdiversetasks,modalities,and EthicalConsiderations
baselines,wethereforeconductedexperimentson
|     |     |     |     |     |     |     | Potential | Risks. | ConSensus |     | is  | a general | multi- |
| --- | --- | --- | --- | --- | --- | --- | --------- | ------ | --------- | --- | --- | --------- | ------ |
feasiblesubsetsofeachdatasetratherthanthefull
|          |         |           |        |             |          |       | modal sensing |           | framework |                | that | can be | applied to |
| -------- | ------- | --------- | ------ | ----------- | -------- | ----- | ------------- | --------- | --------- | -------------- | ---- | ------ | ---------- |
| dataset. | Future  | work      | should | investigate | the      | scal- |               |           |           |                |      |        |            |
|          |         |           |        |             |          |       | domains       | including |           | health-related |      | tasks. | In high-   |
| ability  | of this | framework | to     | larger      | datasets | and   |               |           |           |                |      |        |            |
stakesapplicationssuchasclinicaldecisionsupport
long-termsensingpopulations,aswellasstrategies
ormentalhealthassessment,incorrectpredictions
forreducinginferenceoverheadwithoutsacrificing
ormisleadingmodel-generatedreasoningmaylead
robustness.
|           |       |              |             |           |                |     | toinappropriateuseractions. |     |       |           | AsLLMsmaypro- |         |             |
| --------- | ----- | ------------ | ----------- | --------- | -------------- | --- | --------------------------- | --- | ----- | --------- | ------------- | ------- | ----------- |
|           |       |              |             |           |                |     | duce hallucinated           |     | or    | poorly    | calibrated    |         | interpreta- |
| This      | work  | is currently | limited     | to        | classification |     |                             |     |       |           |               |         |             |
|           |       |              |             |           |                |     | tions, deploying            |     | such  | systems   |               | without | adequate    |
| tasks, as | there | is no        | established | benchmark |                | for |                             |     |       |           |               |         |             |
|           |       |              |             |           |                |     | safeguards                  | and | human | oversight |               | may     | introduce   |
evaluatingLLM-basedmultimodalsensingacross
|              |      |           |          |          |           |        | safety risks.                           |            | We emphasize |     | that            | ConSensus | is in-   |
| ------------ | ---- | --------- | -------- | -------- | --------- | ------ | --------------------------------------- | ---------- | ------------ | --- | --------------- | --------- | -------- |
| broader      | task | types.    | We thus  | curated  | an        | evalu- |                                         |            |              |     |                 |           |          |
|              |      |           |          |          |           |        | tendedforresearchandexploratoryuseonly. |            |              |     |                 |           | Any      |
| ation suite  | by   | selecting | datasets | with     | objective |        |                                         |            |              |     |                 |           |          |
|              |      |           |          |          |           |        | real-world                              | deployment |              | in  | safety-critical |           | contexts |
| ground-truth |      | labels    | enable   | rigorous | and       | repro- |                                         |            |              |     |                 |           |          |
shouldincorporaterigorousvalidation,regulatory
| ducibleaccuracy-basedevaluation. |     |     |     | Asaresult,our |     |     |             |     |                       |     |     |              |     |
| -------------------------------- | --- | --- | --- | ------------- | --- | --- | ----------- | --- | --------------------- | --- | --- | ------------ | --- |
|                                  |     |     |     |               |     |     | compliance, |     | and human-in-the-loop |     |     | supervision. |     |
evaluationdoesnotcoverhuman-centricreasoning
Furtherresearchisrequiredtoestablishreliability
| orsubjectivejudgmenttasks. |     |     |     | Extendingtheframe- |     |     |     |     |     |     |     |     |     |
| -------------------------- | --- | --- | --- | ------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- |
guarantees,calibrationmechanisms,anddomain-
| work to | such | domains | would | require | specialized |     |     |     |     |     |     |     |     |
| ------- | ---- | ------- | ----- | ------- | ----------- | --- | --- | --- | --- | --- | --- | --- | --- |
specificsafeguardsbeforeapplyingsuchsystems
| data collection |     | protocols | and | human | annotations |     |     |     |     |     |     |     |     |
| --------------- | --- | --------- | --- | ----- | ----------- | --- | --- | --- | --- | --- | --- | --- | --- |
toprecision-sensitiveapplications.
toassessthequality,coherence,andusefulnessof
|     |     |     |     |     |     |     | UseofLLMs. |     | WeusedLLMsforlanguagepolish- |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ---------- | --- | ---------------------------- | --- | --- | --- | --- |
generatedreasoning.
ingofthemanuscriptandcodeformatting.
| This              | work | focuses | primarily | on         | establishing |        |     |     |     |     |     |     |     |
| ----------------- | ---- | ------- | --------- | ---------- | ------------ | ------ | --- | --- | --- | --- | --- | --- | --- |
| modality-specific |      | agents  | and       | the hybrid |              | fusion |     |     |     |     |     |     |     |
References
| protocol. | As  | a result, | we  | did | not incorpo- |     |     |     |     |     |     |     |     |
| --------- | --- | --------- | --- | --- | ------------ | --- | --- | --- | --- | --- | --- | --- | --- |
rate advanced prompting strategies, such as Self- Nimeesha Chan, Felix Parker, William C Bennett,
TianyiWu,MungYaoJia,JamesFacklerMD,and
Consistency(SC)oriterativeSelf-Refinement(SR),
|             |               |               |           |            |         |       | Kimia   | Ghobadi. | 2024.       | Leveraging |           | LLMs | for mul-   |
| ----------- | ------------- | ------------- | --------- | ---------- | ------- | ----- | ------- | -------- | ----------- | ---------- | --------- | ---- | ---------- |
| applied     | on top        | of ConSensus. |           | Similarly, |         | while |         |          |             |            |           |      |            |
|             |               |               |           |            |         |       | timodal | medical  | time        | series     | analysis. | In   | Proceed-   |
| multi-agent | collaboration |               | protocols |            | such as | ReC-  |         |          |             |            |           |      |            |
|             |               |               |           |            |         |       | ings of | the      | 9th Machine |            | Learning  | for  | Healthcare |
oncile could potentially improve performance by Conference,volume252ofProceedingsofMachine
LearningResearch.PMLR.
integratingconfidencesignalsintothesemanticfu-
sionprocess,weprioritizedisolatingandvalidating
JustinChen,SwarnadeepSaha,andMohitBansal.2024.
| the effectiveness |     | of the | core | protocol | without | in- |            |     |             |     |            |          |      |
| ----------------- | --- | ------ | ---- | -------- | ------- | --- | ---------- | --- | ----------- | --- | ---------- | -------- | ---- |
|                   |     |        |      |          |         |     | ReConcile: |     | Round-table |     | conference | improves | rea- |
troducingadditionalcomponents. Theseadvanced soningviaconsensusamongdiverseLLMs. InPro-
ceedingsofthe62ndAnnualMeetingoftheAssocia-
combinationsrepresentpromisingfuturedirections
|               |     |               |     |              |     |      | tionforComputationalLinguistics(Volume1: |     |     |     |     |     | Long |
| ------------- | --- | ------------- | --- | ------------ | --- | ---- | ---------------------------------------- | --- | --- | --- | --- | --- | ---- |
| for enhancing |     | the reasoning |     | capabilities | of  | both |                                          |     |     |     |     |     |      |
Papers),pages7066–7085,Bangkok,Thailand.As-
modalityagentsandfusionagents.
sociationforComputationalLinguistics.
Weutilizednon-fine-tunedLLMstodemonstrate MarquisdeCondorcet.1785. Essayontheapplication
ofanalysistotheprobabilityofmajoritydecisions.
| the generalizability |     | of  | our | framework. |     | We ex- |     |     |     |     |     |     |     |
| -------------------- | --- | --- | --- | ---------- | --- | ------ | --- | --- | --- | --- | --- | --- | --- |
Paris: ImprimerieRoyale,page1785.
pectthatfurtherspecialization,suchasfine-tuning
agents on modality-specific data or integrating JosephDelPreto, ChaoLiu, YiyueLuo, MichaelFos-
Retrieval-AugmentedGeneration(RAG)wouldfur- hey,YunzhuLi,AntonioTorralba,WojciechMatusik,
|                         |     |     |                     |     |     |     | andDanielaRus.2022. |     |     | Actionsense: |     | Amultimodal |     |
| ----------------------- | --- | --- | ------------------- | --- | --- | --- | ------------------- | --- | --- | ------------ | --- | ----------- | --- |
| therimproveperformance. |     |     | Bydemonstratingthat |     |     |     |                     |     |     |              |     |             |     |
datasetandrecordingframeworkforhumanactivities
rolespecializationandstructureddatainstructions
|     |     |     |     |     |     |     | usingwearablesensorsinakitchenenvironment. |     |     |     |     |     | In  |
| --- | --- | --- | --- | --- | --- | --- | ------------------------------------------ | --- | --- | --- | --- | --- | --- |
aloneyieldsignificantgains,weestablishafoun-
AdvancesinNeuralInformationProcessingSystems,
dational step toward more complex multimodal volume35,pages13800–13813.CurranAssociates,
Inc.
| systems. | Assensor-specializedLLMscontinueto |     |       |                |     |      |               |     |          |       |     |             |       |
| -------- | ---------------------------------- | --- | ----- | -------------- | --- | ---- | ------------- | --- | -------- | ----- | --- | ----------- | ----- |
| emerge,  | ConSensus                          | can | serve | as a guideline |     | pro- |               |     |          |       |     |             |       |
|          |                                    |     |       |                |     |      | Danny Driess, |     | Fei Xia, | Mehdi | S.  | M. Sajjadi, | Corey |
tocolfordesigningeffectivecollaborationamong
Lynch,AakankshaChowdhery,BrianIchter,Ayzaan
heterogeneous,modality-awareagents. Wahid, Jonathan Tompson, Quan Vuong, Tianhe
32959

Yu, Wenlong Huang, Yevgen Chebotar, Pierre Ser- Yubin Kim, Xuhai Xu, Daniel McDuff, Cynthia
manet,DanielDuckworth,SergeyLevine,Vincent Breazeal, and Hae Won Park. 2024. Health-llm:
Vanhoucke,KarolHausman,MarcToussaint,Klaus Largelanguagemodelsforhealthpredictionviawear-
InProceedingsofthefifthConfer-
| Greff, and | 3 others. |     | 2023. | Palm-e: | an  | embodied | ablesensordata. |     |     |     |     |     |     |
| ---------- | --------- | --- | ----- | ------- | --- | -------- | --------------- | --- | --- | --- | --- | --- | --- |
multimodallanguagemodel. InProceedingsofthe enceonHealth,Inference,andLearning,volume248
40thInternationalConferenceonMachineLearning, ofProceedingsofMachineLearningResearch,pages
| ICML’23.JMLR.org. |     |     |     |     |     |     | 522–539.PMLR. |     |     |     |     |     |     |
| ----------------- | --- | --- | --- | --- | --- | --- | ------------- | --- | --- | --- | --- | --- | --- |
Jinghan Du, Minghua Hu, and Weining Zhang. 2020. Patrick Langer, Thomas Kaar, Max Rosenblattl,
|                                          |     |     |     |     |     |     | Maxwell | A.  | Xu, Winnie | Chow, | Martin |     | Maritsch, |
| ---------------------------------------- | --- | --- | --- | --- | --- | --- | ------- | --- | ---------- | ----- | ------ | --- | --------- |
| Missingdataprobleminthemonitoringsystem: |     |     |     |     |     | A   |         |     |            |       |        |     |           |
review. IEEESensorsJournal,20(23):13984–13998. Aradhana Verma, Brian Han, Daniel Seung Kim,
|     |     |     |     |     |     |     | Henry | Chubb, | Scott | Ceresnak, | Aydin | Zahedivash, |     |
| --- | --- | --- | --- | --- | --- | --- | ----- | ------ | ----- | --------- | ----- | ----------- | --- |
Yilun Du, Shuang Li, Antonio Torralba, Joshua B. Alexander Tarlochan Singh Sandhu, Fatima Ro-
Tenenbaum, and Igor Mordatch. 2024. Improving driguez, Daniel McDuff, Elgar Fleisch, Oliver
Aalami,FilipeBarata,andPaulSchmiedmayer.2025.
factualityandreasoninginlanguagemodelsthrough
multiagentdebate. InProceedingsofthe41stInter- Opentslm: Time-serieslanguagemodelsforreason-
nationalConferenceonMachineLearning,ICML’24. ing over multivariate medical text- and time-series
| JMLR.org. |     |     |     |     |     |     | data.  | Preprint,arXiv:2510.02410. |          |     |      |        |         |
| --------- | --- | --- | --- | --- | --- | --- | ------ | -------------------------- | -------- | --- | ---- | ------ | ------- |
|           |     |     |     |     |     |     | Guohao | Li, Hasan                  | Hammoud, |     | Hani | Itani, | Dmitrii |
AaronGrattafiori,AbhimanyuDubey,AbhinavJauhri,
|               |         |          |       |         |       |        | Khizbullin,   |     | and Bernard | Ghanem. |        | 2023.       | Camel: |
| ------------- | ------- | -------- | ----- | ------- | ----- | ------ | ------------- | --- | ----------- | ------- | ------ | ----------- | ------ |
| Abhinav       | Pandey, | Abhishek |       | Kadian, | Ahmad | Al-    |               |     |             |         |        |             |        |
|               |         |          |       |         |       |        | Communicative |     | agents      | for     | "mind" | exploration | of     |
| Dahle, Aiesha |         | Letman,  | Akhil | Mathur, | Alan  | Schel- |               |     |             |         |        |             |        |
ten,AlexVaughan,AmyYang,AngelaFan,Anirudh largelanguagemodelsociety. InAdvancesinNeural
Goyal, Anthony Hartshorn, Aobo Yang, Archi Mi- InformationProcessingSystems,volume36,pages
51991–52008.CurranAssociates,Inc.
| tra, Archie                 | Sravankumar,               |     | Artem | Korenev,        |     | Arthur |             |        |     |          |       |      |       |
| --------------------------- | -------------------------- | --- | ----- | --------------- | --- | ------ | ----------- | ------ | --- | -------- | ----- | ---- | ----- |
| Hinsvark,and542others.2024. |                            |     |       | Thellama3herdof |     |        |             |        |     |          |       |      |       |
|                             |                            |     |       |                 |     |        | Tian Liang, | Zhiwei | He, | Wenxiang | Jiao, | Xing | Wang, |
| models.                     | Preprint,arXiv:2407.21783. |     |       |                 |     |        |             |        |     |          |       |      |       |
YanWang,RuiWang,YujiuYang,ShumingShi,and
A.AliHeydari,KenGu,VidyaSrinivas,HongYu,Zhi- ZhaopengTu.2024. Encouragingdivergentthinking
inlargelanguagemodelsthroughmulti-agentdebate.
hanZhang,YuweiZhang,AkshayParuchuri,Qian
|     |     |     |     |     |     |     | In Proceedings |     | of the | 2024 | Conference | on  | Empiri- |
| --- | --- | --- | --- | --- | --- | --- | -------------- | --- | ------ | ---- | ---------- | --- | ------- |
He,HamidPalangi,NovaHammerquist,AhmedA.
calMethodsinNaturalLanguageProcessing,pages
Metwally,BrentWinslow,YubinKim,KumarAyush,
17889–17904,Miami,Florida,USA.Associationfor
YuzheYang,GirishNarayanswamy,MaxwellA.Xu,
ComputationalLinguistics.
| Jake Garrison, |             | Amy | Armento | Lee,     | and    | 19 others. |     |     |     |     |     |     |     |
| -------------- | ----------- | --- | ------- | -------- | ------ | ---------- | --- | --- | --- | --- | --- | --- | --- |
| 2025.          | The anatomy |     | of a    | personal | health | agent.     |     |     |     |     |     |     |     |
XinLiu,DanielMcDuff,GezaKovacs,IsaacGalatzer-
Preprint,arXiv:2508.20148.
Levy,JacobSunshine,JieningZhan,Ming-ZherPoh,
|     |     |     |     |     |     |     | Shun | Liao, | Paolo Di | Achille, | and | Shwetak | Patel. |
| --- | --- | --- | --- | --- | --- | --- | ---- | ----- | -------- | -------- | --- | ------- | ------ |
SiruiHong,MingchenZhuge,JonathanChen,Xiawu
|     |     |     |     |     |     |     | 2023. | Large | language | models | are | few-shot | health |
| --- | --- | --- | --- | --- | --- | --- | ----- | ----- | -------- | ------ | --- | -------- | ------ |
Zheng,YuhengCheng,JinlinWang,CeyaoZhang,
|            |        |      |        |      |        |       | learners. | Preprint,arXiv:2305.15525. |     |     |     |     |     |
| ---------- | ------ | ---- | ------ | ---- | ------ | ----- | --------- | -------------------------- | --- | --- | --- | --- | --- |
| zili wang, | Steven | Yau, | Zijuan | Lin, | Liyang | Zhou, |           |                            |     |     |     |     |     |
ChenyuRan,LingfengXiao,ChenglinWu,andJür-
|                                            |     |       |          |     |      |          | F Lotte, | L Bougrain,       | A   | Cichocki,  | M     | Clerc, | M Con-    |
| ------------------------------------------ | --- | ----- | -------- | --- | ---- | -------- | -------- | ----------------- | --- | ---------- | ----- | ------ | --------- |
| gen Schmidhuber.                           |     | 2024. | Metagpt: |     | Meta | program- |          |                   |     |            |       |        |           |
|                                            |     |       |          |     |      |          | gedo,    | A Rakotomamonjy,  |     |            | and F | Yger.  | 2018. A   |
| mingforamulti-agentcollaborativeframework. |     |       |          |     |      | In       |          |                   |     |            |       |        |           |
|                                            |     |       |          |     |      |          | review   | of classification |     | algorithms |       | for    | eeg-based |
InternationalConferenceonRepresentationLearn-
|     |     |     |     |     |     |     | brain–computerinterfaces:a10yearupdate. |     |     |     |     |     | Journal |
| --- | --- | --- | --- | --- | --- | --- | --------------------------------------- | --- | --- | --- | --- | --- | ------- |
ing,volume2024,pages23247–23275.
ofNeuralEngineering,15(3):031005.
Xinmeng Hou, Wuqi Wang, Long Yang, Hao Lin, Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob N.
JinglunFeng,HaigenMin,andXiangmoZhao.2025.
|             |             |          |            |            |                |          | Foerster,       | Jeff                                  | Clune,               | and David | Ha. | 2024. | The ai |
| ----------- | ----------- | -------- | ---------- | ---------- | -------------- | -------- | --------------- | ------------------------------------- | -------------------- | --------- | --- | ----- | ------ |
| Driveagent: | Multi-agent |          | structured |            | reasoning      | with     |                 |                                       |                      |           |     |       |        |
|             |             |          |            |            |                |          | scientist:      | Towardsfullyautomatedopen-endedscien- |                      |           |     |       |        |
| llm and     | multimodal  |          | sensor     | fusion     | for autonomous |          |                 |                                       |                      |           |     |       |        |
|             |             |          |            |            |                |          | tificdiscovery. |                                       | CoRR,abs/2408.06292. |           |     |       |        |
| driving.    | IEEE        | Robotics | and        | Automation |                | Letters, |                 |                                       |                      |           |     |       |        |
10(11):12189–12196. AmanMadaan, NiketTandon,PrakharGupta,Skyler
|     |     |     |     |     |     |     | Hallinan, | Luyu | Gao, | Sarah | Wiegreffe, |     | Uri Alon, |
| --- | --- | --- | --- | --- | --- | --- | --------- | ---- | ---- | ----- | ---------- | --- | --------- |
Sheikh Asif Imran, Mohammad Nur Hossain Khan, Nouha Dziri, Shrimai Prabhumoye, Yiming Yang,
| Subrata | Biswas, | and | Bashima | Islam. | 2025. | Llasa: |          |        |             |     |        |           |     |
| ------- | ------- | --- | ------- | ------ | ----- | ------ | -------- | ------ | ----------- | --- | ------ | --------- | --- |
|         |         |     |         |        |       |        | Shashank | Gupta, | Bodhisattwa |     | Prasad | Majumder, |     |
A sensor-aware llm for natural language reason- Katherine Hermann, Sean Welleck, Amir Yazdan-
ing of human activity from imu data. Preprint, bakhsh, and Peter Clark. 2023. Self-refine: Itera-
arXiv:2406.14498. tiverefinementwithself-feedback. InAdvancesin
NeuralInformationProcessingSystems,volume36,
| B. Kemp, | A.H. | Zwinderman, |     | B. Tuk, | H.A.C. | Kam- |     |     |     |     |     |     |     |
| -------- | ---- | ----------- | --- | ------- | ------ | ---- | --- | --- | --- | --- | --- | --- | --- |
pages46534–46594.CurranAssociates,Inc.
| phuisen,andJ.J.L.Oberye.2000. |     |     |     | Analysisofasleep- |     |     |     |     |     |     |     |     |     |
| ----------------------------- | --- | --- | --- | ----------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
dependent neuronal feedback loop: the slow-wave MetaAI.2025. Thellama4herd: Thebeginningofa
microcontinuity of the eeg. IEEE Transactions on neweraofnativelymultimodalaiinnovation. Tech-
BiomedicalEngineering,47(9):1185–1194. nicalreport,MetaPlatforms,Inc.
32960

OpenAI, :, Sandhini Agarwal, Lama Ahmad, Jason AssociationforComputationalLinguistics(Volume1:
Ai, Sam Altman, Andy Applebaum, Edwin Arbus, LongPapers),pages6106–6131,Bangkok,Thailand.
RahulK.Arora,YuBai,BowenBaker,HaimingBao, AssociationforComputationalLinguistics.
| Boaz Barak, | Ally | Bennett, | Tyler | Bertao, | Nivedita |     |     |     |     |     |     |
| ----------- | ---- | -------- | ----- | ------- | -------- | --- | --- | --- | --- | --- | --- |
XuezhiWang,JasonWei,DaleSchuurmans,QuocVLe,
| Brett, Eugene | Brevdo, |     | Greg Brockman, |     | Sebastien |     |     |     |     |     |     |
| ------------- | ------- | --- | -------------- | --- | --------- | --- | --- | --- | --- | --- | --- |
EdH.Chi,SharanNarang,AakankshaChowdhery,
| Bubeck,and108others.2025. |     |     |     | gpt-oss-120b&gpt- |     |     |     |     |     |     |     |
| ------------------------- | --- | --- | --- | ----------------- | --- | --- | --- | --- | --- | --- | --- |
oss-20bmodelcard. Preprint,arXiv:2508.10925. andDennyZhou.2023. Self-consistencyimproves
|     |     |     |     |     |     | chainofthoughtreasoninginlanguagemodels. |     |     |     |     | In  |
| --- | --- | --- | --- | --- | --- | ---------------------------------------- | --- | --- | --- | --- | --- |
XiaominOuyangandManiSrivastava.2024. Llmsense: TheEleventhInternationalConferenceonLearning
| Harnessing               | llms | for high-level |                    | reasoning | over spa- | Representations. |           |         |       |        |           |
| ------------------------ | ---- | -------------- | ------------------ | --------- | --------- | ---------------- | --------- | ------- | ----- | ------ | --------- |
| tiotemporalsensortraces. |      |                | In2024IEEE3rdWork- |           |           |                  |           |         |       |        |           |
|                          |      |                |                    |           |           | Qingyun          | Wu, Gagan | Bansal, | Jieyu | Zhang, | Yiran Wu, |
shoponMachineLearningonEdgeinSensorSys-
|     |     |     |     |     |     | Beibin | Li, Erkang | Zhu, | Li Jiang, | Xiaoyun | Zhang, |
| --- | --- | --- | --- | --- | --- | ------ | ---------- | ---- | --------- | ------- | ------ |
tems(SenSys-ML),pages9–14.
ShaokunZhang,JialeLiu,AhmedHassanAwadallah,
ChenQian,WeiLiu,HongzhangLiu,NuoChen,Yufan RyenWWhite,DougBurger,andChiWang.2024.
Dang,JiahaoLi,ChengYang,WeizeChen,Yusheng Autogen: Enablingnext-genLLMapplicationsvia
Su, Xin Cong, Juyuan Xu, Dahai Li, Zhiyuan Liu, multi-agent conversations. In First Conference on
| andMaosongSun.2024. |          |              | ChatDev: | Communicative |             | LanguageModeling. |     |     |     |     |     |
| ------------------- | -------- | ------------ | -------- | ------------- | ----------- | ----------------- | --- | --- | --- | --- | --- |
| agents for          | software | development. |          | In            | Proceedings |                   |     |     |     |     |     |
HuataoXu,LiyingHan,QiruiYang,MoLi,andMani
| of the 62nd | Annual | Meeting | of  | the Association | for |     |     |     |     |     |     |
| ----------- | ------ | ------- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- |
ComputationalLinguistics(Volume1: LongPapers), Srivastava.2024. Penetrativeai: Makingllmscom-
pages15174–15186,Bangkok,Thailand.Association prehendthephysicalworld. InACL(Findings),pages
| forComputationalLinguistics. |     |     |     |     |     | 7324–7341. |     |     |     |     |     |
| ---------------------------- | --- | --- | --- | --- | --- | ---------- | --- | --- | --- | --- | --- |
ValentinRadu,CatherineTong,SouravBhattacharya, XinXu,BeiZhang,TingtingXu,andJunyiTang.2025.
NicholasD.Lane,CeciliaMascolo,MaheshK.Ma- Aneffectiveandinterpretablesleepstageclassifica-
rina, and Fahim Kawsar. 2018. Multimodal deep tionapproachusingmulti-domainelectroencephalo-
Bioengineering,
learningforactivityandcontextrecognition. Proc. gramandelectrooculogramfeatures.
| ACMInteract.Mob.WearableUbiquitousTechnol., |     |     |     |     |     | 12(3). |     |     |     |     |     |
| ------------------------------------------- | --- | --- | --- | --- | --- | ------ | --- | --- | --- | --- | --- |
1(4).
|     |     |     |     |     |     | Hyungjun | Yoon, | Biniyam | Aschalew | Tolera, | Taesik |
| --- | --- | --- | --- | --- | --- | -------- | ----- | ------- | -------- | ------- | ------ |
Attila Reiss and Didier Stricker. 2012. Introducing a Gong,KiminLee,andSung-JuLee.2024. Bymy
new benchmarked dataset for activity monitoring. eyes: Groundingmultimodallargelanguagemodels
In201216thInternationalSymposiumonWearable withsensordataviavisualprompting. InProceed-
ingsofthe2024ConferenceonEmpiricalMethods
Computers,pages108–109.
inNaturalLanguageProcessing,pages2219–2241,
PhilipSchmidt,AttilaReiss,RobertDuerichen,Claus
Miami,Florida,USA.AssociationforComputational
| Marberger, | and | Kristof | Van Laerhoven. |     | 2018. In- | Linguistics. |     |     |     |     |     |
| ---------- | --- | ------- | -------------- | --- | --------- | ------------ | --- | --- | --- | --- | --- |
troducingwesad,amultimodaldatasetforwearable
stress and affect detection. In Proceedings of the Xiaofan Yu, Lanxiang Hu, Benjamin Reichman, Dy-
20thACMInternationalConferenceonMultimodal lanChu,RushilChandrupatla,XiyuanZhang,Larry
Interaction,ICMI’18,page400–408,NewYork,NY, Heck,andTajanaS.Rosing.2025. Sensorchat: An-
USA.AssociationforComputingMachinery. swering qualitative and quantitative questions dur-
|     |     |     |     |     |     | inglong-termmultimodalsensorinteractions. |     |     |     |     | Proc. |
| --- | --- | --- | --- | --- | --- | ----------------------------------------- | --- | --- | --- | --- | ----- |
LemingShen,QiangYang,YuanqingZheng,andMoLi. ACMInteract.Mob.WearableUbiquitousTechnol.,
| 2025. AutoIOT: |     | LLM-Driven |     | Automated | Natural | 9(3). |     |     |     |     |     |
| -------------- | --- | ---------- | --- | --------- | ------- | ----- | --- | --- | --- | --- | --- |
LanguageProgrammingforAIoTApplications,page
468–482. Association for Computing Machinery, Jusheng Zhang, Yijia Fan, Wenjun Lin, Ruiqi Chen,
NewYork,NY,USA. Haoyi Jiang, Wenhao Chai, Jian Wang, and Keze
|     |     |     |     |     |     | Wang. | 2025a. | GAM-agent: |     | Game-theoretic | and |
| --- | --- | --- | --- | --- | --- | ----- | ------ | ---------- | --- | -------------- | --- |
DavidStrömbäck,SangxiaHuang,andValentinRadu.
uncertainty-awarecollaborationforcomplexvisual
| 2020. Mm-fit: |     | Multimodaldeeplearningforauto- |     |     |     |            |                                   |     |     |     |     |
| ------------- | --- | ------------------------------ | --- | --- | --- | ---------- | --------------------------------- | --- | --- | --- | --- |
|               |     |                                |     |     |     | reasoning. | InTheThirty-ninthAnnualConference |     |     |     |     |
maticexerciseloggingacrosssensingdevices. Proc. onNeuralInformationProcessingSystems.
ACMInteract.Mob.WearableUbiquitousTechnol.,
| 4(4). |     |     |     |     |     | YuweiZhang,KumarAyush,SiyuanQiao,A.AliHey- |     |     |     |     |     |
| ----- | --- | --- | --- | --- | --- | ------------------------------------------ | --- | --- | --- | --- | --- |
dari,GirishNarayanswamy,MaxwellAXu,Ahmed
JindongWang,YiqiangChen,ShujiHao,XiaohuiPeng, Metwally,JinhuaXu,JakeGarrison,XuhaiXu,Tim
| andLishaHu.2019.     |     | Deeplearningforsensor-based |     |                    |     |          |          |          |     |                |       |
| -------------------- | --- | --------------------------- | --- | ------------------ | --- | -------- | -------- | -------- | --- | -------------- | ----- |
|                      |     |                             |     |                    |     | Althoff, | Yun Liu, | Pushmeet |     | Kohli, Jiening | Zhan, |
| activityrecognition: |     | Asurvey.                    |     | PatternRecognition |     |          |          |          |     |                |       |
MarkMalhotra,ShwetakPatel,CeciliaMascolo,Xin
| Letters,119:3–11. |     | DeepLearningforPatternRecog- |     |     |     |                                             |              |        |            |     |           |
| ----------------- | --- | ---------------------------- | --- | --- | --- | ------------------------------------------- | ------------ | ------ | ---------- | --- | --------- |
|                   |     |                              |     |     |     | Liu,DanielMcDuff,andYuzheYang.2025b.        |              |        |            |     | Sen-      |
| nition.           |     |                              |     |     |     | sorLM:Learningthelanguageofwearablesensors. |              |        |            |     |           |
|                   |     |                              |     |     |     | In The                                      | Thirty-ninth | Annual | Conference |     | on Neural |
QinengWang,ZihaoWang,YingSu,HanghangTong,
InformationProcessingSystems.
| andYangqiuSong.2024. |     |     | Rethinkingtheboundsof |     |     |     |     |     |     |     |     |
| -------------------- | --- | --- | --------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
LLMreasoning:Aremulti-agentdiscussionsthekey?
| In Proceedings |     | of the 62nd | Annual | Meeting | of the |     |     |     |     |     |     |
| -------------- | --- | ----------- | ------ | ------- | ------ | --- | --- | --- | --- | --- | --- |
32961

| Dataset | Task |     |     |     | #Classes | Sensormodalities |     |     |     |     |     |
| ------- | ---- | --- | --- | --- | -------- | ---------------- | --- | --- | --- | --- | --- |
RESP(Chest)
| WESAD | Affectivestaterecognition |     |     |     | 3   | ACC | ECG EMG | EDA | TEMP |     |     |
| ----- | ------------------------- | --- | --- | --- | --- | --- | ------- | --- | ---- | --- | --- |
TEMP(Wrist)
|          |                          |     |     |     |     | ACC         | PPG EDA |            |         |      |     |
| -------- | ------------------------ | --- | --- | --- | --- | ----------- | ------- | ---------- | ------- | ---- | --- |
| SleepEDF | Sleepstageclassification |     |     |     | 5   |             |         |            |         |      |     |
|          |                          |     |     |     |     | EEG(Fpz-Cz) |         | EEG(Pz-Oz) | EOG EMG | RESP |     |
ActionSense Kitchenactivityrecognition 5 ACC ANG EMG(Leftarm), ACC ANG EMG(Rightarm)
|       |                        |     |     |     |     |            | (Ear |               |             | Waist) |     |
| ----- | ---------------------- | --- | --- | --- | --- | ---------- | ---- | ------------- | ----------- | ------ | --- |
|       |                        |     |     |     |     | ACC        | GYR  | Leftwrist     | Rightwrist  |        |     |
| MMFit | Gymexerciserecognition |     |     |     | 10  |            | ×    |               |             |        |     |
|       |                        |     |     |     |     | MAG(Waist) |      | HR (Leftwrist | Rightwrist) |        |     |
×
| PAMAP2 | Dailyactivityrecognition |     |     |     | 12  |     | (Hand |       | Ankle) |     |     |
| ------ | ------------------------ | --- | --- | --- | --- | --- | ----- | ----- | ------ | --- | --- |
|        |                          |     |     |     |     | ACC | GYR × | Chest |        |     |     |
Table3: Summaryofmultimodalsensingdatasetsandtheirrespectivesensormodalities.
| Sensor | Extractedfeatures |     |     |     |     |     |     |     |     |     |     |
| ------ | ----------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ACC GYR
Mean,std,andabsoluteintegralforeachaxis(x,y,z)andmagnitude.Peakfrequencyperaxis.
MAG ANG
Heartrate(HR):MeanandstdofHRderivedfrominter-beatintervals.
HRvariability(HRV):RMSSD,pNN50,TINN,andstd.
ECG PPG
Frequencydomain:PowerinULF(0.01–0.04Hz),LF(0.04–0.15Hz),HF(0.15–0.4Hz),andUHF(0.4–1.0
Hz).Totalpower,LF/HFratio,relativepowers,andnormalizedLF/HFcomponents.
Mean,std,min,max,slope,anddynamicrange(5Hzlow-passfiltered).
| EDA | Tonic(SCL):Mean,std,andcorrelationwithtime. |     |     |     |     |     |     |     |     |     |     |
| --- | ------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Phasic(SCR):Mean,std,eventcount,sumofmagnitudes,totalduration,andareaundercurve(AUC).
Chain1(high-pass):Mean,std,dynamicrange,absoluteintegral,median,10th/90thpercentiles.Mean/me-
| EMG | dian/peakfrequencyandspectralenergyacrosssevenbands(0–350Hz). |     |     |     |     |     |     |     |     |     |     |
| --- | ------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Chain2(50Hzlow-pass):Peakcount,mean/std/sumofpeakamplitudes,andnormalizedsumofamplitudes.
Inhalation/exhalationdurations(mean,std,ratio),stretch,inspirationvolume,respirationrate,andaverage
| RESP | cycleduration(0.1–0.35Hzbandpass). |     |     |     |     |     |     |     |     |     |     |
| ---- | ---------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Mean,std,min,max,slope,anddynamicrange.
TEMP
Frequencybands:Delta,theta,alpha,beta,spindle,K-complex,andsawtooth.
Bandfeatures:Mean,std,variance,dynamicrange,peakcount,zero-crossingrate,varianceoffirst-order
EEG
difference,andabsolutepower(Welch’smethod).
Ratios:Delta/theta,theta/alpha,alpha/beta,and(delta+theta)/(alpha+beta).
TimeDomain:Mean,std,variance,dynamicrange,zero-crossings,andfirst-orderdifferencevariance.
EOG Eyemovements:Largemovementcount(>120µV within1.5s)anddifferencevariance(cleansignal).
Spectral:Slow(0.5–2Hz)andrapid(2–5Hz)powerratiosrelativetototalpower(0.5–30Hz).
|                  |     | Table4: | Summaryoffeaturesextractedfordifferentsensortypes. |     |     |              |     |                           |                   |                |     |
| ---------------- | --- | ------- | -------------------------------------------------- | --- | --- | ------------ | --- | ------------------------- | ----------------- | -------------- | --- |
| A DatasetDetails |     |         |                                                    |     |     | windowsize). |     | ForWESAD,wefocusedonthree |                   |                |     |
|                  |     |         |                                                    |     |     | affective    |     | states:                   | baseline, stress, | and amusement. |     |
Overview. Table3summarizesthetasksandsensor ForSleepEDF,weutilizedthestandardsleepstages
(W,N1,N2,N3,andREM),excludinginfrequent
| modalities | for each | dataset. | The | datasets | include |     |     |     |     |     |     |
| ---------- | -------- | -------- | --- | -------- | ------- | --- | --- | --- | --- | --- | --- |
fivetoelevenmodalitiespertask,covering12dis- classes. InActionSense,wegroupedthelabelsinto
tinct sensor types collected from diverse devices fivehigh-levelcategories(spreading,peeling/slic-
ing,jaroperations,wiping,andtablewaretasks)fol-
andbodylocations,demonstratingbroaddiversity
lowingthecategorizationinDelPretoetal.(2022);
insensingconfigurations.
“pouring”wasexcludedduetoinsufficientsamples.
| Data Preprocessing. |     |     | Following | the | protocols |     |     |     |     |     |     |
| ------------------- | --- | --- | --------- | --- | --------- | --- | --- | --- | --- | --- | --- |
Weutilizeddatafromboththeleftandrightarm-
| established       | in the | original | publications   |          | (Schmidt  |                                |                                    |     |                    |            |         |
| ----------------- | ------ | -------- | -------------- | -------- | --------- | ------------------------------ | ---------------------------------- | --- | ------------------ | ---------- | ------- |
|                   |        |          |                |          |           | bands.                         | ForMMFit,weexcludeddatafromtheleft |     |                    |            |         |
| et al., 2018;     | Kemp   | et       | al., 2000;     | DelPreto | et        | al.,                           |                                    |     |                    |            |         |
|                   |        |          |                |          |           | smartphoneduetosamplesparsity. |                                    |     |                    | ForPAMAP2, |         |
| 2022; Strömbäcket |        | al.,     | 2020; Reissand |          | Stricker, |                                |                                    |     |                    |            |         |
|                   |        |          |                |          |           | we                             | selected                           | 12  | of the 18 original | activity   | classes |
2012),rawsensordataweresegmentedusingslid-
(e.g.,walking,cycling,ironing)thatprovidedsuffi-
| ingwindows. | Topreventdataleakagebetweenfew- |     |     |     |     |     |     |     |     |     |     |
| ----------- | ------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
cientsampledensity.
| shot examples | and | target | samples, | we  | employed |     |     |     |     |     |     |
| ------------- | --- | ------ | -------- | --- | -------- | --- | --- | --- | --- | --- | --- |
non-overlappingwindows(wherestepsizeequals Feature Extraction. Features were extracted ac-
32962

Method WESAD SleepEDF ActionSense MMFit PAMAP2 Avg.
Modalityagents(single-round)
+Debate 0.907 0.024 0.588 0.031 0.607 0.031 0.953 0.012 0.551 0.026 0.721 0.025
± ± ± ± ± ±
+MAD 0.847 0.030 0.551 0.030 0.591 0.030 0.960 0.011 0.581 0.026 0.706 0.025
± ± ± ± ± ±
+CMD 0.899 0.025 0.575 0.032 0.608 0.031 0.964 0.011 0.553 0.026 0.720 0.025
± ± ± ± ± ±
+ReConcile 0.886 0.026 0.557 0.030 0.596 0.031 0.944 0.013 0.566 0.026 0.710 0.025
± ± ± ± ± ±
+SemanticFusion 0.825 0.031 0.580 0.031 0.605 0.033 0.964 0.011 0.559 0.026 0.707 0.026
± ± ± ± ± ±
+StatisticalFusion 0.927 0.021 0.592 0.032 0.597 0.033 0.960 0.011 0.534 0.026 0.722 0.026
± ± ± ± ± ±
ConSensus 0.880 0.029 0.600 0.031 0.611 0.031 0.967 0.010 0.558 0.026 0.723 0.026
± ± ± ± ± ±
Table5: ComparisonofConSensuswithmulti-agentdebatebaselinesunderequaltokencost(withoutiterative
debaterounds). Resultsfortheindividualsemanticandstatisticalfusionagentsarealsoreportedforreference. The
bestandsecond-bestaccuraciesarehighlightedinboldandunderline,respectively.
cordingtodataset-specificguidelinesorestablished whilepreservingtheoriginalclassandsubjectdis-
signal processing methods (Schmidt et al., 2018; tributions,andthesamesubsetswereusedacross
Xuetal.,2025),assummarizedinTable4. Toeval- allbaselinestoensurefaircomparison. Thisstrat-
uatesystemrobustnessagainstsensorfailure,we egywasadoptedsolelytomakecomparisonacross
simulated10%, 30%, and50%modalitydropout methodscomputationallyfeasibleunderidentical
rates by randomly masking sensor streams with budgets, rather than as a requirement of the pro-
zerospriortofeatureextraction. Detailedtaskde- posedframework.
scriptions,classdefinitions,andfeatureextraction We construct a single maximally large and di-
procedures were stored as metadata and dynam- verse testsplitfor eachdatasetto maximizesam-
ically parsed into the LLM prompts to provide plecoverageunderlimitedcomputationalbudgets.
environmentalcontext. Since ConSensus is training-free and determinis-
tic (temperature= 0 for all methods except Self-
DataSplit. Wespliteachdatasetintoanexample
Consistency),themainsourceofrandomnessarises
set(for1-shotin-contextlearning)andatestsetto
from dataset subsampling. We therefore report
prevent data leakage. We adopt a within-subject
standarddeviationsusing1,000-iterationbootstrap
splitstrategy,assumingeachuserprovidesasingle
resamplingtoestimatevarianceoversamples. This
datainstanceperclasswithminimaleffort. Sensor
evaluationprotocolisadoptedtoprioritizebroad
datasuchasEEGexhibitsubstantialinter-subject
benchmarkcoveragewithmultipletasksandsen-
domainshift(Lotteetal.,2018;Wangetal.,2019),
sors,ratherthantorestrictstatisticalrigor.
whichevenremainsanopenchallengeinthesens-
ingcommunity. SinceLLMsarehighlysensitive
B ResultsinMacro-F1
to in-context examples, cross-subject examples
can incur significant performance variance. As Table6reportsthemainresultsintermsofmacro-
our primary goal is to analyze multimodal fusion F1. Sincetheevaluateddatasetsareclass-balanced,
behavior under controlled conditions, we adopt the macro-F1 results show trends similar to the
within-subjectcalibrationtoisolatefusioneffects accuracyresultsinTable1.
fromconfoundingdomain-shiftfactors.
C Multi-AgentDebatePerformance
DataSubsampling. Duetothehightokencostof
withoutIterativeRounds
processing heavy sensor feature sequences with
multiple LLMs (gpt-oss-20B, gpt-oss-120B, Inourmainexperiments,multi-agentdebatebase-
Llama-3.1-8B-Instruct, and Llama-4-Scout- lines (Debate, MAD, CMD, ReConcile) employ
17B-16E) and multi-agent baselines that require twoadditionaliterativeroundstorefineinitialpre-
iterativedebaterounds,weevaluateConSensuson dictions. These additional rounds incur substan-
balanceddatasetsubsets. Wesample50instances tiallyhighertokencostthanConSensus. Without
perclassforWESAD,SleepEDF,andActionSense these iterative rounds, Debate and CMD reduce
(datasetswith<10classes), and30instancesper tomajorityvoting,equivalenttoourstatisticalfu-
classforMMFitandPAMAP2(datasetswith 10 sionagent,whileMADreducestoanLLMjudge,
≥
classes),resultingintestsetsof150–360samples equivalenttooursemanticfusionagent. ReConcile
per task. Subsampling was performed uniformly differsbyapplyingconfidence-weightedvoting.
32963

| Method |     | WESAD |     | SleepEDF |     | ActionSense | MMFit |     | PAMAP2 |     | Avg. |
| ------ | --- | ----- | --- | -------- | --- | ----------- | ----- | --- | ------ | --- | ---- |
Single-agentbaselines
SingleAgent 0.787 0.034 0.498 0.033 0.569 0.032 0.772 0.043 0.493 0.019 0.624 0.015
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+Self-Consistency 0.779 0.034 0.513 0.032 0.537 0.031 0.859 0.021 0.491 0.019 0.636 0.013
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+Self-Refine 0.617 0.095 0.536 0.032 0.501 0.055 0.734 0.052 0.492 0.018 0.576 0.025
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Modalityagents+multi-agentdebatebaselines
+Debate 0.904 0.025 0.569 0.031 0.609 0.031 0.956 0.012 0.494 0.018 0.706 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+MAD 0.843 0.031 0.532 0.030 0.592 0.031 0.960 0.011 0.509 0.018 0.687 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+CMD 0.896 0.025 0.553 0.033 0.607 0.031 0.963 0.011 0.493 0.018 0.703 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+ReConcile 0.884 0.027 0.535 0.031 0.595 0.031 0.942 0.014 0.507 0.018 0.692 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Modalityagents+fusionagents(ours)
+SemanticFusion 0.821 0.032 0.553 0.031 0.600 0.031 0.963 0.011 0.482 0.018 0.684 0.012
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
+StatisticalFusion 0.925 0.022 0.573 0.031 0.598 0.030 0.959 0.011 0.475 0.018 0.706 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ConSensus 0.877 0.027 0.581 0.031 0.611 0.031 0.966 0.011 0.488 0.018 0.705 0.011
|     |     |     | ±   |     | ±   | ±   |     | ±   | ±   |     | ±   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Table6: ComparisonofConSensuswithbaselinemethodsintermsofmacro-F1.
Tocompareperformanceundercomparableto- Dataset Supervised ConSensus
kenbudgetswithConSensus,weevaluateallbase-
|                                             |                                   |                |           |           |         | WESAD       |     | 0.903 | 0.032 | 0.880 | 0.029 |
| ------------------------------------------- | --------------------------------- | -------------- | --------- | --------- | ------- | ----------- | --- | ----- | ----- | ----- | ----- |
| lines without                               | iterative                         | debate         | rounds.   | Table     | 5 re-   |             |     |       | ±     |       | ±     |
|                                             |                                   |                |           |           |         | SleepEDF    |     | 0.829 | 0.004 | 0.600 | 0.031 |
| ports the                                   | results. Debate                   |                | and CMD   | exhibit   | iden-   |             |     |       | ±     |       | ±     |
|                                             |                                   |                |           |           |         | ActionSense |     | 0.917 |       | 0.611 |       |
| tical performance                           |                                   | to statistical | fusion,   |           | and MAD |             |     |       | 0.013 |       | 0.031 |
|                                             |                                   |                |           |           |         |             |     |       | ±     |       | ±     |
|                                             |                                   |                |           |           |         | MMFit       |     | 0.999 | 0.004 | 0.967 | 0.010 |
| mirrors semantic                            | fusion,                           | as             | expected. | ReConcile |         |             |     |       |       |       |       |
|                                             |                                   |                |           |           |         |             |     |       | ±     |       | ±     |
|                                             |                                   |                |           |           |         | PAMAP2      |     | 0.944 | 0.010 | 0.558 | 0.026 |
| showsreducedaccuracy(71.0%)wheniterativere- |                                   |                |           |           |         |             |     |       | ±     |       | ±     |
|                                             |                                   |                |           |           |         | Avg.        |     | 0.918 |       | 0.723 |       |
| finementisremoved,performing1.3%lowerthan   |                                   |                |           |           |         |             |     |       | 0.013 |       | 0.026 |
|                                             |                                   |                |           |           |         |             |     |       | ±     |       | ±     |
| ConSensus.                                  | Overall,ConSensusconsistentlyout- |                |           |           |         |             |     |       |       |       |       |
Table7: Comparisonbetweenasupervisedmodeland
performsdebate-basedbaselinesunderequaltoken
|     |     |     |     |     |     | ConSensusintermsofaccuracy. |     |     |     | Thesupervisedmodel |     |
| --- | --- | --- | --- | --- | --- | --------------------------- | --- | --- | --- | ------------------ | --- |
cost,demonstratingthatitshybridfusionachieves is trained on the same feature representations, while
superioraccuracywithoutrelyingonexpensiveit-
ConSensusoperatesinatraining-freesetting.
erativedeliberation.
E RobustnesstoNoise
Toassessrobustnessundersensorcorruptionthat
D ComparisontoSupervisedModels
|     |     |     |     |     |     | may arise | in  | practical | deployments, |     | we evaluate |
| --- | --- | --- | --- | --- | --- | --------- | --- | --------- | ------------ | --- | ----------- |
ConSensusunderAdditiveWhiteGaussianNoise
While ConSensus is designed as a training-free (AWGN)at10dBSNR.Table8reportstheresults.
framework,wecompareittoasupervisedbaseline Overall,theperformancetrendsremainsimilarto
toprovideanupper-boundreference. Weevaluate the main results in Table 1, with limited degra-
a Linear Discriminant Analysis (LDA) classifier, dation under additional noise. We interpret this
followingpriormultimodalfusionwork(Schmidt robustnessasstemmingfromtwofactors: first,the
etal.,2018),usingthesamefeaturerepresentations feature-based prompting relies on statistical and
providedtotheLLMprompts. Foreachdataset,we frequency-domain descriptors that remain infor-
trainLDAon60%ofthesampleswithoutoverlap mative under moderate perturbation; second, our
withthetestset. Table7reportstheresults. hybridfusionmechanismmitigatestheimpactof
|     |     |     |     |     |     | noisy | modalities | by  | aggregating | complementary |     |
| --- | --- | --- | --- | --- | --- | ----- | ---------- | --- | ----------- | ------------- | --- |
Thesupervisedbaselineachievesstrongperfor-
|          |            |         |          |     |           | evidenceacrossagents. |     |     | Theseresultssupportthe |     |     |
| -------- | ---------- | ------- | -------- | --- | --------- | --------------------- | --- | --- | ---------------------- | --- | --- |
| mance by | leveraging | labeled | training |     | data. Al- |                       |     |     |                        |     |     |
practicalapplicabilityofConSensusinnoisyenvi-
thoughConSensusoperateswithouttask-specific
ronments.
trainingorretraining,itstillperformsstronglyon
selecteddatasets,includingWESADandMMFit.
F PromptTemplates
ThissuggeststhatConSensuscanbeusefulinde-
ploymentsettingswherelabeleddataarelimitedor We provide the detailed prompts used in the
trainingisinfeasible. single-agent baseline and ConSensus for the
32964

Method WESAD SleepEDF ActionSense MMFit PAMAP2 Avg.
Single-Agent 0.780 0.033 0.512 0.033 0.544 0.031 0.907 0.017 0.578 0.026 0.664 0.028
± ± ± ± ± ±
SemanticFusion 0.833 0.030 0.536 0.032 0.556 0.031 0.963 0.011 0.564 0.026 0.691 0.026
± ± ± ± ± ±
StatisticalFusion 0.913 0.023 0.528 0.032 0.616 0.031 0.980 0.008 0.542 0.025 0.716 0.024
± ± ± ± ± ±
ConSensus 0.860 0.028 0.528 0.032 0.580 0.031 0.967 0.010 0.561 0.026 0.699 0.025
± ± ± ± ± ±
Table8: PerformanceunderadditivewhiteGaussiannoise(AWGN)at10dBSNR.ResultsshowthatConSensus
preservessimilarrelativeperformancetrendstothecleansettingundermoderatesensorcorruption.
SleepEDF(Kempetal.,2000)dataset. Wepresent
interpretation:
the SYSTEM and USER prompts for each special-
Exampleof <class 1>:
izedagent. Tomaintainbrevity,recurringcontent
-<feature name>: <value>
or dataset-specific parameters are represented as
-(repeatedforallmodalityfeatures)
placeholders(e.g.,<classes>).
Exampleof <class 2>: ...
Single-Agent Baseline. The system prompt as- (repeatedforallexamples)
signstheagent’sroleanddetailsthetaskcontext.
Currentsamplefeatures: ...
Theuserpromptprovidesaone-shotexampleand
themultimodalfeatures. Itmandatesastructured
Please provide your answer for the task
JSONoutputtofacilitateautomatedparsingofthe among<classes>andthereasoningforyour
agent’sreasoning.
answer. Notethatthesensorfeaturesmightbe
wrongduetothedatacollectionorprocessing.
System prompt
Youcanevaluatethequalityofthefeaturesby
checkingtheexamplesyouhave.
Youaremultimodalsensingagentthatsolves
a sensing task. You have the following
Respond in the following strict JSON
informationaboutthetask:
format: {"REASON": "<Reasoning for the
Task: Classify the user’s sleep stage:
answer>", "ANSWER": "<Answer among
<classes>, based on physiological signals
<classes>>"}
collectedfromwearablesensors.
Donotincludeanyadditionaltextoutsideof
Classes: <description of the classes>
theJSON.
Youwillreceivesensorfeaturesfrommultiple
modalities, and you have the following
Modality Agents. We provide a modality agent
informationaboutthemodality: {<modality
prompt for EEG-Pz-Oz in the SleepEDF dataset.
1>: {"Data collection": <data collection
Thisagenthasamodality-specificrolewhileusing
protocol>, "Feature extraction": <feature
thesametasktemplateasthesingle-agentbaseline.
extraction methods>}, <modality 2>: ...,
It follows the same user prompt structure as the
(repeatedforallmodalities)}
single-agent baseline; the only difference is that
itincludesonlytheEEG-Pz-Ozfeaturesinsteadof
Your goal is to analyze the features and
thefullmultimodalfeatureset.
provide a reasoned answer using your
knowledge.
System prompt
YouareEEG-Pz-Ozagentthatsolvesasensing
User prompt
task.
You have received sensor features from <task description prompt>
multiplemodalities:
Examples:
User prompt
Sensor values might not always align with
your inherent knowledge due to differences You have received sensor features from
in data collection or processing. So, we EEG-Pz-Ozmodality:
includedafewlabeledexamplestohelpyour <modality-specific example prompt>
32965

<modality-specific sample prompt> You are on the side that the correct answer
|              |     |         |     |     |     |     | <majority-voted |     |              | answer> |         |           |
| ------------ | --- | ------- | --- | --- | --- | --- | --------------- | --- | ------------ | ------- | ------- | --------- |
|              |     |         |     |     |     |     | is              |     |              |         |         | which is  |
| <instruction |     | prompt> |     |     |     |     | the majority    |     | answer.      | Based   | on      | the given |
| <formatting  |     | prompt> |     |     |     |     | reasonings      |     | and answers, |         | provide | a final   |
reasonedanswerforthetask.
| SemanticFusionAgent. |     |     | Weassigntheroleofa |     |     |     |     |     |     |     |     |     |
| -------------------- | --- | --- | ------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- |
fusion agent and instruct it to aggregate multiple For agents who provided different answers
outputsfromthemodalityagentstosolvethetask. from <majority-voted answer>, explain
The outputs fromall modality agents are merged why their reasoning is likely affected by
|            |     |             |     |            |            |     | noiseorunreliablesignalinterpretation. |     |     |     |     | Stay |
| ---------- | --- | ----------- | --- | ---------- | ---------- | --- | -------------------------------------- | --- | --- | --- | --- | ---- |
| and passed | to  | the prompt. |     | It is then | instructed | to  |                                        |     |     |     |     |      |
generateafinaloutputbasedonitsownknowledge consistent with the position that the correct
| andexpertise. |        |     |     |     |     |     | answerislikely<majority-voted |     |         |     |     | answer>. |
| ------------- | ------ | --- | --- | --- | --- | --- | ----------------------------- | --- | ------- | --- | --- | -------- |
|               |        |     |     |     |     |     | <formatting                   |     | prompt> |     |     |          |
| System        | prompt |     |     |     |     |     |                               |     |         |     |     |          |
Youareafusionagentthatsolvesamultimodal HybridFusionAgent. Thehybridfusionagentis
guidedbyasystempromptthatassignsittherole
| sensing | task | based | on  | interpretations | from |     |     |     |     |     |     |     |
| ------- | ---- | ----- | --- | --------------- | ---- | --- | --- | --- | --- | --- | --- | --- |
ofacoordinatorforreconcilingtheoutputsofthe
multiplesensingagents.
<task description prompt> fusionagents. Itisprovidedwith(i)themodality
|     |     |     |     |     |     |     | agents’  | outputs | and (ii)    | the responses |         | from both   |
| --- | --- | --- | --- | --- | --- | --- | -------- | ------- | ----------- | ------------- | ------- | ----------- |
|     |     |     |     |     |     |     | semantic | and     | statistical | fusion        | agents. | Its task is |
Youwillreceivereasoningsandanswersfrom
|     |     |     |     |     |     |     | to evaluate | these | responses | and | provide | the final |
| --- | --- | --- | --- | --- | --- | --- | ----------- | ----- | --------- | --- | ------- | --------- |
multipleagentsbasedontheirinterpretations
| ofdifferentmodalities. |     |     | Yourgoalistoprovide |     |     |     | consolidatedoutput. |     |     |     |     |     |
| ---------------------- | --- | --- | ------------------- | --- | --- | --- | ------------------- | --- | --- | --- | --- | --- |
afinalreasonedanswerforthetask.
|          |          |     |           |      |          |     | System                                   | prompt  |            |     |                    |     |
| -------- | -------- | --- | --------- | ---- | -------- | --- | ---------------------------------------- | ------- | ---------- | --- | ------------------ | --- |
| User     | prompt   |     |           |      |          |     | Youareacoordinatoragentthatsolvesamulti- |         |            |     |                    |     |
|          |          |     |           |      |          |     | modal                                    | sensing | task based |     | on interpretations |     |
| You have | received |     | responses | from | multiple |     |                                          |         |            |     |                    |     |
frommultiplesensingagents.
sensingagents:
|                  |     |           |      |           |          |     | <task | description |     | prompt> |     |     |
| ---------------- | --- | --------- | ---- | --------- | -------- | --- | ----- | ----------- | --- | ------- | --- | --- |
| {"EEG-Fpz-Cz":   |     | <modality |      | agent     | output>, |     |       |             |     |         |     |     |
|                  |     |           |      | (repeated | for      | all |       |             |     |         |     |     |
| "EMG-submental": |     |           | ..., |           |          |     |       |             |     |         |     |     |
Youwillreceivereasoningsandanswersfrom
modalityagents)}
|         |      |            |           |             |            |     | multiple       | agents, | each                      | interpreting |           | different   |
| ------- | ---- | ---------- | --------- | ----------- | ---------- | --- | -------------- | ------- | ------------------------- | ------------ | --------- | ----------- |
|         |      |            |           |             |            |     | modalities,    |         | as well as                | two          | fusion    | agents that |
| Using   | your | own        | knowledge | and         | expertise, |     |                |         |                           |              |           |             |
|         |      |            |           |             |            |     | have           | already | aggregated                | these        | responses | in          |
| analyze | the  | reasonings |           | and answers |            | and |                |         |                           |              |           |             |
|         |      |            |           |             |            |     | differentways. |         | Yourgoalistocoordinatethe |              |           |             |
provideafinalreasonedanswer.
responsesfromthefusionagentsandprovide
| <formatting |     | prompt> |     |     |     |     |     |     |     |     |     |     |
| ----------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
afinalreasonedanswerforthetask.
|             |        |        |     | The statistical |     | fusion |      |        |     |     |     |     |
| ----------- | ------ | ------ | --- | --------------- | --- | ------ | ---- | ------ | --- | --- | --- | --- |
| Statistical | Fusion | Agent. |     |                 |     |        |      |        |     |     |     |     |
|             |        |        |     |                 |     |        | User | prompt |     |     |     |     |
agentsharesthesamesystempromptastheseman-
ticfusionagentbututilizesadistinctuserprompt.
Youhavereceivedthefollowinginformation.
| Itisprovidedwiththe<majority-voted |     |     |     |     | answer> |     |                                            |     |     |     |     |     |
| ---------------------------------- | --- | --- | --- | --- | ------- | --- | ------------------------------------------ | --- | --- | --- | --- | --- |
|                                    |     |     |     |     |         |     | 1. Originalresponsesfromindividualmodality |     |     |     |     |     |
andtaskedwithjustifyingthisconsensusbyiden-
agents:
| tifying | potential | failure | modes | in  | the dissenting |     |            |     |               |     |         |     |
| ------- | --------- | ------- | ----- | --- | -------------- | --- | ---------- | --- | ------------- | --- | ------- | --- |
|         |           |         |       |     |                |     | <responses |     | from modality |     | agents> |     |
modalityagents.
| User     | prompt   |     |           |      |          |     | 2. Responsesfromfusionagents: |     |          |             |     |        |
| -------- | -------- | --- | --------- | ---- | -------- | --- | ----------------------------- | --- | -------- | ----------- | --- | ------ |
|          |          |     |           |      |          |     | <response                     |     | from the | semantic    |     | fusion |
| You have | received |     | responses | from | multiple |     | agent>                        |     |          |             |     |        |
|          |          |     |           |      |          |     | <response                     |     | from the | statistical |     | fusion |
sensingagents:
| <responses |     | from | modality | agents> |     |     | agent> |     |     |     |     |     |
| ---------- | --- | ---- | -------- | ------- | --- | --- | ------ | --- | --- | --- | --- | --- |
32966

Your task is to determine the responses currentdata. Incontrast,theotherstages(W,
from the fusion agents and provide a final N1,N2,N3)allhaveinhale/exhaleratiosbelow
reasonedanswerforthetask. 1anddifferentmeandurations. Therefore,the
| <formatting |     | prompt> |     |     |     | mostconsistentmatchisREM.","ANSWER": |     |     |     |     |     |
| ----------- | --- | ------- | --- | --- | --- | ------------------------------------ | --- | --- | --- | --- | --- |
"REM"}
G QualitativeAnalysis
We present outputs from the single-agent base- Semantic Fusion Agent. In the previous exam-
lineandConSensustoillustratethecollaborative ple,whileseveralmodalityagentsprovidesincor-
decision-makingprocess,usingexamplesfromthe rectclassifications,theEEG-Pz-Ozandrespiration
SleepEDFdataset. agents correctly identify the REM stage. The se-
In this example, the manticfusionagentsuccessfullyresolvesthiscross-
| Single-Agent | Baseline. |     |     |     |     |     |     |     |     |     |     |
| ------------ | --------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ground-truth label is REM, but the single-agent modalconflictbyprioritizingthehigh-fidelityevi-
baselineincorrectlypredictsN2. Whiletheagent dencecorrectmodalityagents.
| performs | plausible | reasoning |     | on the spectral | fea- |     |     |     |     |     |     |
| -------- | --------- | --------- | --- | --------------- | ---- | --- | --- | --- | --- | --- | --- |
tures,itfailstointegratethesubtlerespiratorycues
LLM response(Semanticfusionagent)
thatoutputREMfromlightsleep.
|     |     |     |     |     |     | {"REASON": |     | "The | most | reliable | indica- |
| --- | --- | --- | --- | --- | --- | ---------- | --- | ---- | ---- | -------- | ------- |
LLM response(Sinlge-agent)
|     |     |     |     |     |     | tor of | sleep | stage | is the | EEG. | While |
| --- | --- | --- | --- | --- | --- | ------ | ----- | ----- | ------ | ---- | ----- |
{"REASON": "The ratio of (delta+theta) to the frontal channel (Fpz-Cz) shows a high
(delta+theta)/(alpha+beta)ratiotypicalofN2,
| (alpha+beta) |     | for both | Fpz-Cz | (9.34) | and Pz- |               |     |         |         |          |       |
| ------------ | --- | -------- | ------ | ------ | ------- | ------------- | --- | ------- | ------- | -------- | ----- |
|              |     |          |        |        |         | the posterior |     | channel | (Pz-Oz) | displays | a ra- |
Oz(3.75)fallsbetweenthetypicalvaluesfor
wakefulness ( 6.1 and 1.5) and stage N2 tio (3.75) that lies between the typical REM
≈
( 10.6 and 4.5). The delta power (86.75) value( 2.6)andtheN2value( 4.5),andits
|           |      |       |          |       |         | ≈              |     |        |             | ≈     |       |
| --------- | ---- | ----- | -------- | ----- | ------- | -------------- | --- | ------ | ----------- | ----- | ----- |
| ≈         |      |       |          |       |         | other features |     | (lower | alpha/beta, | lower | vari- |
| is higher | than | in N1 | but much | lower | than in |                |     |        |             |       |       |
ance)aremoreconsistentwithREMthanwith
| deep sleep | (N3). | Alpha | and | beta powers | are |     |     |     |     |     |     |
| ---------- | ----- | ----- | --- | ----------- | --- | --- | --- | --- | --- | --- | --- |
lowerthaninN1/N2buthigherthaninwake- deeperstages. Therespiratorypatternshows
|               |            |       |            |              |        | an inhale/exhale                         |     | ratio | >1 and | a respiration |     |
| ------------- | ---------- | ----- | ---------- | ------------ | ------ | ---------------------------------------- | --- | ----- | ------ | ------------- | --- |
| fulness,      | indicating | a     | transition | toward       | sleep. |                                          |     |       |        |               |     |
|               |            |       |            |              |        | rate( 13breaths/min)characteristicofREM. |     |       |        |               |     |
| The k-complex |            | power | and        | EMG activity | are    |                                          |     |       |        |               |     |
∼
low, suggesting a lighter sleep stage. EOG EMGamplitudeislowcomparedwithwakeful-
showsmanylargeeyemovementsandahigh ness,whichalignswithREMmuscleatonia,al-
thoughitisnotaslowaswouldbeseenindeep
slow-movementratio,whichismoreconsistent
sleep. EOGindicatesahighslow-movement
withwakeorN1ratherthanREM.Overall,the
featurepatternbestmatchesstageN2,thein- ratio,butthiscanbeinfluencedbysensornoise
|                                  |     |     |     |     |       | andisnotadefinitivemarkerforN3. |     |     |     |     | Consid- |
| -------------------------------- | --- | --- | --- | --- | ----- | ------------------------------- | --- | --- | --- | --- | ------- |
| termediatesleepstage.","ANSWER": |     |     |     |     | "N2"} |                                 |     |     |     |     |         |
eringthestrongerevidencefromEEG(poste-
|     |     |     |     |     |     | rior channel) |     | and respiration, |     | the overall | pat- |
| --- | --- | --- | --- | --- | --- | ------------- | --- | ---------------- | --- | ----------- | ---- |
However,whenisolatingtherespirationdatavia
a specialized modality agent, the correct stage is ternpointstoREMsleep. Thereforethemost
plausibleclassificationisREM.","ANSWER":
identified:
"REM"}
LLM response(Respirationmodalityagent)
| {"REASON": |     | "The current |     | sample shows | an  |          |     |          |        |       |            |
| ---------- | --- | ------------ | --- | ------------ | --- | -------- | --- | -------- | ------ | ----- | ---------- |
|            |     |              |     |              |     | However, | the | semantic | fusion | agent | is suscep- |
inhaledurationlongerthanexhale(ratio1.39) tible to prior-knowledge bias, where it may over-
and an inhale mean of 2.49 s versus exhale rely on a single modality output even when it is
mean of 1.79 s, which aligns with the REM incorrect. For example, in an N1 stage sample,
| example | where | the inhale |     | is longer than | the |             |     |            |     |             |       |
| ------- | ----- | ---------- | --- | -------------- | --- | ----------- | --- | ---------- | --- | ----------- | ----- |
|         |       |            |     |                |     | we observed | a   | case where | the | respiration | agent |
exhale (ratio 1.33). Other REM characteris- incorrectlysuggestedN2;despitethemajorityof
tics—suchasarelativelyhighrespirationrate otheragentscorrectlyidentifyingN1,thesemantic
| ( 13breaths/min),moderateduration( |     |     |     |     | 4.6s), |     |     |     |     |     |     |
| ---------------------------------- | --- | --- | --- | --- | ------ | --- | --- | --- | --- | --- | --- |
agenterroneouslyfollowedtherespirationagent.
| ∼   |     |     |     |     | ∼   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
andmoderatestretch—arealsoreflectedinthe
32967

LLM response(Semanticfusionagent)
rangebetweenwakefulnessanddeeperstages,
withmeanandstandarddeviationvalues,per-
| {"REASON":    |      | "The most | reliable |                 | signals for |           |            |            |                |             |       |
| ------------- | ---- | --------- | -------- | --------------- | ----------- | --------- | ---------- | ---------- | -------------- | ----------- | ----- |
|               |      |           |          |                 |             | centiles, | and peak   | statistics |                | that align  | with  |
| sleep staging |      | are the   | EEG      | and respiration |             |           |            |            |                |             |       |
|               |      |           |          |                 |             | published | N1 values. | These      |                | two signals | are   |
| measures.     | Both | EEG       | channels | report          | low-        |           |            |            |                |             |       |
|               |      |           |          |                 |             | the gold  | standards  | for        | distinguishing |             | wake, |
amplitude,low-poweractivity,whichisincon-
|     |     |     |     |     |     | N1, N2, | N3, and | REM, | so their | agreement |     |
| --- | --- | --- | --- | --- | --- | ------- | ------- | ---- | -------- | --------- | --- |
sistentwithdeepsleep(N3)thatwouldshow
|     |     |     |     |     |     | strongly supports |     | an N1 | classification. |     | The |
| --- | --- | --- | --- | --- | --- | ----------------- | --- | ----- | --------------- | --- | --- |
high-amplitudeslowwaves,andalsoinconsis-
|           |      |       |       |           |      | other modalities |     | provide | weaker     | or  | conflict- |
| --------- | ---- | ----- | ----- | --------- | ---- | ---------------- | --- | ------- | ---------- | --- | --------- |
| tent with | REM, | which | would | typically | show |                  |     |         |            |     |           |
|           |      |       |       |           |      | ing evidence.    | The | EOG     | horizontal |     | channel,  |
characteristicsawtoothactivityandhigherdy-
whileshowinglowrapid-movementpowerand
| namic     | range.    | The EOG | channel’s |         | lack of |                    |     |        |     |               |     |
| --------- | --------- | ------- | --------- | ------- | ------- | ------------------ | --- | ------ | --- | ------------- | --- |
|           |           |         |           |         |         | high slow-movement |     | power, |     | also exhibits | an  |
| large eye | movements |         | rules     | out REM | and is  |                    |     |        |     |               |     |
unusuallyhighdynamicrangeandaverylow
| compatible | with | both | light | and intermediate |     |     |     |     |     |     |     |
| ---------- | ---- | ---- | ----- | ---------------- | --- | --- | --- | --- | --- | --- | --- |
differencevariance,whicharetypicalofmea-
| stages, | but does | not distinguish |     | N1  | from N2. |     |     |     |     |     |     |
| ------- | -------- | --------------- | --- | --- | -------- | --- | --- | --- | --- | --- | --- |
surementartifactsorelectrodemisplacement.
Therespirationdatashowsamoderatestretch
|       |        |               |     |      |         | Because | eye-movement |     | activity | is  | only one |
| ----- | ------ | ------------- | --- | ---- | ------- | ------- | ------------ | --- | -------- | --- | -------- |
| ( 2.2 | 109L), | a respiration |     | rate | of 13.4 |         |              |     |          |     |          |
≈ ×
componentofREMandN3,relyingonitalone
| bpm, and | exhale/inhale |     | durations | around | 2.2 |                                      |     |     |     |     |     |
| -------- | ------------- | --- | --------- | ------ | --- | ------------------------------------ | --- | --- | --- | --- | --- |
|          |               |     |           |        |     | canmisclassifylightsleepasdeepsleep. |     |     |     |     | The |
s—valuesthatfallsquarelywithinthetypical
EEG-Pz-OzchannelindicatesREMbasedon
rangeforstageN2andarelesscompatiblewith
|           |         |        |          |     |            | low dynamic | range | and | sawtooth | power, | yet |
| --------- | ------- | ------ | -------- | --- | ---------- | ----------- | ----- | --- | -------- | ------ | --- |
| the lower | volume, | longer | duration |     | pattern of |             |       |     |          |        |     |
its(delta+theta)/(alpha+beta)ratioisinterme-
N3ortheshorter,higher-ratepatternofREM.
diateandthealpha/betaratioishigherthanthe
TheEMGsignalisintermediatebetweenwake-
REMprototype,suggestingnoiseorcross-talk
fulnessanddeeperstages,againpointingtoa
|                                       |     |     |     |     |       | fromtheadjacentfrontalchannel. |     |     |     | Finally,the |     |
| ------------------------------------- | --- | --- | --- | --- | ----- | ------------------------------ | --- | --- | --- | ----------- | --- |
| transitionalstageratherthandeepsleep. |     |     |     |     | Given |                                |     |     |     |             |     |
respiratorysignalsuggestsN2duetomoderate
thatthemajorityofmodalities(EEG,respira-
|     |     |     |     |     |     | breath duration |     | and volume, |     | but respiration |     |
| --- | --- | --- | --- | --- | --- | --------------- | --- | ----------- | --- | --------------- | --- |
tion,EMG)leantowardanintermediatesleep
aloneisapoordiscriminatorbetweenN2and
stageandtheEOGdoesnotprovideevidence
|     |     |     |     |     |     | N3 and is | highly | variable | across | individuals. |     |
| --- | --- | --- | --- | --- | --- | --------- | ------ | -------- | ------ | ------------ | --- |
forREM,themostconsistentclassificationis
|                     |     |     |       |     |     | Given the | central | EEG | and EMG | consensus |     |
| ------------------- | --- | --- | ----- | --- | --- | --------- | ------- | --- | ------- | --------- | --- |
| stageN2.","ANSWER": |     |     | "N2"} |     |     |           |         |     |         |           |     |
andtheknownunreliabilityofsingle-modality
cuesinisolation,themostreliableconclusion
Statistical Fusion Agent. To mitigate semantic is that the subject is in the N1 stage.", "AN-
| errors,thestatisticalfusionagentprovidesacom- |     |     |     |     |     | SWER": | "N1"} |     |     |     |     |
| --------------------------------------------- | --- | --- | --- | --- | --- | ------ | ----- | --- | --- | --- | --- |
plementaryperspectivebyanchoringitsreasoning
| tothemajorityconsensus. |     |     | Intheaforementioned |     |     |               |        |     |        |        |       |
| ----------------------- | --- | --- | ------------------- | --- | --- | ------------- | ------ | --- | ------ | ------ | ----- |
|                         |     |     |                     |     |     | Hybrid Fusion | Agent. | The | hybrid | fusion | agent |
failurecase,itidentifiesthatthemajorityofmodal- then evaluates these competing reasoning paths.
ityagentspointtoN1andprovidesajustification
|     |     |     |     |     |     | In the previous | example, |     | it follows | the | statistical |
| --- | --- | --- | --- | --- | --- | --------------- | -------- | --- | ---------- | --- | ----------- |
forwhydissentingagentsarelikelyerroneous.
consensus.
LLM response(Statisticalfusionagent) LLM response(Hybridfusionagent)
{"REASON": "The two modalities that are {"REASON": "The most reliable evidence
most directly linked to sleep stage classifica- comes from the central EEG (Fpz-Cz) and
tion—central EEG (Fpz-Cz) and submental submental EMG, both of which are the
EMG—both point to light sleep (N1). The goldstandardsfordistinguishingsleepstages.
Fpz-Cz feature vector shows low-amplitude, The Fpz-Cz channel shows low-amplitude,
low-power characteristics (high variance rel- low-power activity with variance and delta
ative to N1, low delta power, low delta/theta power values that match the prototypical N1
ratio, and an alpha/beta ratio close to the N1 profile far better than any other stage. The
mean) that match the prototypical N1 pro- submentalEMGisintheintermediateactivity
file far better than any other stage. The sub- rangebetweenwakefulnessanddeeperstages,
mental EMG is in the intermediate activity withmean,standarddeviation,andpeakstatis-
32968

| tics that  | align closely | with published | N1 val- |
| ---------- | ------------- | -------------- | ------- |
| ues. These | two signals   | agree on light | sleep   |
(N1). Othermodalitiesprovideconflictingor
| weakercues: | thePz-OzchannelsuggestsREM |     |     |
| ----------- | -------------------------- | --- | --- |
butitsintermediate(delta+theta)/(alpha+beta)
ratioandhigheralpha/betaratiopointtonoise;
theEOGhorizontalchannelindicatesminimal
rapideyemovements,whichistypicalofboth
N1andN2andnotdecisive;therespirationsig-
nalisconsistentwithN2butrespirationalone
| isapoordiscriminator. |     | Giventheconsensusof |     |
| --------------------- | --- | ------------------- | --- |
themostreliablemodalitiesandtheknownun-
reliabilityofsingle-modalitycuesinisolation,
themostrobustconclusionisthatthesubject
isintheN1stage.","ANSWER":"N1"}
32969