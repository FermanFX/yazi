# Presentation Speech — English

Good afternoon, everyone.

Today, I would like to present our project on Deep Learning-Based Seismic First-Break Picking.

First, I want to explain our approach, why we made certain technical decisions, what we achieved, and, most importantly, the limitations of our work.

## 1. Our Approach and Motivation

The main objective of this project was to develop a deep learning pipeline for automatic seismic first-break picking.

First-break picking is an important task in seismic data processing because it involves identifying the first arrival of seismic waves in recorded signals. These arrival times provide valuable information for further seismic analysis.

Our initial goal was to build a system that could process seismic data, train different deep learning architectures, evaluate their performance, and eventually support model deployment.

We designed the project to support four datasets: Brunswick, Halfmile, Lalor, and Sudbury.

However, supporting multiple datasets in the software architecture does not necessarily mean that we successfully conducted experiments on all of them.

## 2. Methodology and Technical Approach

We developed an end-to-end machine learning pipeline using Python and PyTorch.

The pipeline consists of several stages:

First, we load seismic data from HDF5 files.

Then, we perform preprocessing, including data validation, shot processing, segmentation mask generation, and chunking.

We designed a three-class segmentation approach:

- Class 0 represents the samples before the first break.
- Class 1 represents the samples after the first break.
- Class 2 represents the first-break region, or strip.

For model development, we implemented and integrated several U-Net-based architectures, ranging from extremely lightweight models such as PicoUNet and NanoUNet to larger architectures such as MPSLightUNet and the standard U-Net.

We also integrated different loss functions, including Cross Entropy, Focal Loss, Dice Loss, and Combo Loss.

Our intention was to compare different model architectures and training configurations while considering computational limitations.

## 3. Why Did We Focus on Halfmile?

This is one of the most important aspects of our project.

Although our pipeline was designed to support four datasets, we concentrated our actual experimentation on Halfmile.

There were several reasons for this decision.

First, the other datasets contained a considerable amount of unlabeled data.

Second, they were computationally expensive to process because of their size and memory requirements.

More importantly, we faced a domain-specific challenge.

We did not have sufficient seismic domain expertise to confidently determine how the unlabeled data should be handled.

For example, we could have introduced additional preprocessing techniques, excluded certain traces, or applied different filtering strategies.

However, these decisions could potentially introduce bias, remove useful seismic information, or affect the final first-break picking results.

We did not want to make arbitrary preprocessing decisions simply to make the datasets compatible with our pipeline.

Additionally, we did not have access to the high-performance computing infrastructure that would make extensive experimentation on all four datasets practical.

Therefore, we decided that focusing on Halfmile would be a more responsible approach than producing potentially unreliable results across all datasets.

## 4. Software Engineering and Machine Learning Practices

Although our experimentation was limited to Halfmile, we invested considerable effort in building a reliable and extensible machine learning infrastructure.

We implemented several software engineering and MLOps practices.

These included:

- Modular architecture and configuration management.
- Multiple model architectures through a model factory.
- Automated training and batch orchestration.
- Memory monitoring and automatic fallback configurations.
- Checkpointing and training resumption.
- Experiment tracking through MLflow.
- TensorBoard integration for training visualization.
- Structured logging and error handling.
- Model evaluation and comparison utilities.
- ONNX and TorchScript export support.
- Unit and integration testing.

We also implemented memory-aware training mechanisms to handle different hardware environments, including CPU, CUDA, and Apple Silicon MPS.

Our objective was not simply to train a neural network. We wanted to establish a reproducible and maintainable foundation that could support further research and experimentation.

## 5. Results and What We Actually Achieved

It is important to distinguish between implemented functionality and experimentally validated results.

We developed the infrastructure to support all four datasets and multiple model architectures.

However, our actual experimental work and model evaluation were focused on Halfmile.

We should therefore not claim that we achieved validated first-break picking performance across Brunswick, Lalor, and Sudbury.

Our main achievement was establishing the groundwork for a more comprehensive seismic first-break picking system.

We created a modular pipeline covering data processing, model training, experiment tracking, evaluation, and model export.

We also developed mechanisms for handling computational limitations and managing experiments systematically.

The project is therefore both a machine learning implementation and a software engineering foundation for future seismic research.

## 6. Limitations and Future Work

Of course, our project has limitations.

The most significant limitation is the lack of domain-specific expertise and the computational resources required to investigate the remaining datasets properly.

We also recognize that building a technically functional deep learning pipeline does not automatically guarantee scientifically reliable seismic predictions.

Further work should involve collaboration with seismic domain experts.

Their expertise would help us determine:

- How to handle unlabeled seismic traces appropriately.
- Which preprocessing techniques preserve meaningful seismic information.
- How to validate first-break annotations.
- Which evaluation metrics are most meaningful for the specific geological context.
- How to design experiments across all four datasets.

With appropriate domain guidance and computational resources, the existing infrastructure could be extended to more comprehensive experiments.

## 7. Conclusion

To conclude, our project should be viewed as foundational work rather than a fully validated, production-ready seismic first-break picking solution.

We successfully developed a modular deep learning pipeline, integrated multiple model architectures, implemented experiment tracking and memory management, and established a structured training and evaluation workflow.

However, we deliberately limited our actual experimentation to Halfmile because of the challenges associated with unlabeled data, computational requirements, and the lack of sufficient domain expertise.

We believe that making scientifically responsible decisions is just as important as achieving technical implementation.

We have established the groundwork, and we are open to collaboration with seismic researchers, geophysicists, and experienced machine learning practitioners who can help us take this work further.

Our contribution is not that we solved every aspect of seismic first-break picking, but that we built a structured and extensible foundation upon which more rigorous research can be conducted.

Thank you.

# Təqdimat nitqi — Azərbaycan dilində

Hər vaxtınız xeyir.

Bu gün sizə Dərin Öyrənmə Əsasında Seysmik First-Break Picking layihəmiz haqqında danışmaq istəyirəm.

İlk növbədə layihəyə yanaşmamızı, qəbul etdiyimiz texniki qərarların səbəblərini, əldə etdiyimiz nəticələri və ən əsası, işimizin məhdudiyyətlərini izah edəcəyəm.

## 1. Yanaşmamız və layihənin məqsədi

Layihəmizin əsas məqsədi seysmik məlumatlarda ilk dalğa gəlişlərinin avtomatik müəyyən edilməsi üçün dərin öyrənmə əsaslı bir sistem hazırlamaq idi.

First-break picking seysmik məlumatların emalında mühüm mərhələlərdən biridir. Bu proses qeydə alınmış seysmik siqnallarda dalğaların ilk gəliş anlarının müəyyən edilməsini nəzərdə tutur. Bu məlumatlar sonrakı seysmik analizlər üçün əhəmiyyətlidir.

İlkin məqsədimiz seysmik məlumatları emal edə bilən, müxtəlif dərin öyrənmə arxitekturalarını öyrədə bilən, onların performansını qiymətləndirən və gələcəkdə modellərin tətbiqinə imkan yaradan bir sistem qurmaq idi.

Layihənin proqram arxitekturasını dörd dataset-i dəstəkləyəcək şəkildə hazırladıq: Brunswick, Halfmile, Lalor və Sudbury.

Lakin burada vacib bir məqamı qeyd etmək istəyirəm: proqram arxitekturasının dörd dataset-i dəstəkləməsi həmin dataset-lərin hamısında uğurla eksperimentlər apardığımız demək deyil.

## 2. Metodologiya və texniki yanaşma

Python və PyTorch istifadə edərək başdan sona maşın öyrənməsi pipeline-ı hazırladıq.

Pipeline bir neçə əsas mərhələdən ibarətdir.

İlk olaraq, seysmik məlumatları HDF5 fayllarından yükləyirik.

Daha sonra məlumatların yoxlanılması, shot-ların emalı, seqmentasiya maskalarının yaradılması və məlumatların chunk-lara bölünməsi kimi preprocessing mərhələlərini həyata keçiririk.

Üç sinifdən ibarət seqmentasiya yanaşması tətbiq etdik:

- 0-cı sinif — first-break-dən əvvəlki nümunələr.
- 1-ci sinif — first-break-dən sonrakı nümunələr.
- 2-ci sinif — first-break regionu, yəni xüsusi zolaq.

Model tərəfdə PicoUNet və NanoUNet kimi çox yüngül modellərdən MPSLightUNet və standart U-Net kimi daha böyük arxitekturalara qədər müxtəlif modellər hazırladıq və sistemə inteqrasiya etdik.

Bundan əlavə, Cross Entropy, Focal Loss, Dice Loss və Combo Loss kimi müxtəlif loss funksiyalarını da inteqrasiya etdik.

Məqsədimiz hesablama resurslarının məhdudiyyətlərini nəzərə alaraq müxtəlif modelləri və təlim konfiqurasiyalarını müqayisə etmək idi.

## 3. Niyə əsas diqqətimizi Halfmile dataset-inə yönəltdik?

Bu, layihəmizin ən vacib məqamlarından biridir.

Sistemimizi dörd dataset-i dəstəkləyəcək şəkildə hazırlasaq da, faktiki eksperimentlərimizi əsasən Halfmile dataset-i üzərində apardıq.

Bunun bir neçə səbəbi var idi.

İlk növbədə, digər dataset-lərdə kifayət qədər çox etiketsiz, yəni unlabeled məlumat mövcud idi.

İkinci səbəb isə həmin dataset-lərin ölçüsü və yaddaş tələbləri baxımından daha ağır olması idi.

Amma bundan daha vacib bir problemimiz var idi: bizdə kifayət qədər seysmik sahə üzrə ixtisaslaşmış bilik yox idi.

Etiketsiz məlumatlarla necə davranmalı olduğumuzu elmi baxımdan əsaslandırılmış şəkildə müəyyən etməkdə çətinlik çəkirdik.

Məsələn, əlavə preprocessing tətbiq edə, müəyyən trace-ləri kənarlaşdıra və ya müxtəlif filtrasiya üsullarından istifadə edə bilərdik.

Lakin bu qərarlar məlumatlarda mövcud olan faydalı seysmik informasiyanın itirilməsinə, qərəzli nəticələrə və ya yekun first-break picking performansının dəyişməsinə səbəb ola bilərdi.

Sadəcə dataset-ləri pipeline-a uyğunlaşdırmaq üçün elmi əsaslandırması olmayan preprocessing qərarları vermək istəmədik.

Digər tərəfdən, bütün dörd dataset üzərində geniş eksperimentlər aparmaq üçün kifayət qədər yüksək performanslı hesablama infrastrukturu da mövcud deyildi.

Buna görə də bütün dataset-lər üzrə potensial olaraq etibarsız nəticələr əldə etməkdənsə, Halfmile üzərində fokuslanmağın daha düzgün və məsuliyyətli qərar olduğunu düşündük.

## 4. Software Engineering və Machine Learning praktikaları

Eksperimentlərimiz Halfmile ilə məhdudlaşsa da, etibarlı və genişləndirilə bilən maşın öyrənməsi infrastrukturu qurmaq üçün ciddi iş gördük.

Layihədə bir sıra Software Engineering və MLOps praktikalarını tətbiq etdik.

Bunlara daxildir:

- Modul əsaslı arxitektura və konfiqurasiya idarəetməsi.
- Model factory vasitəsilə müxtəlif model arxitekturalarının idarə olunması.
- Avtomatlaşdırılmış təlim və batch orchestration.
- Yaddaş monitorinqi və avtomatik fallback konfiqurasiyaları.
- Checkpoint və təlimi davam etdirmə mexanizmləri.
- MLflow vasitəsilə eksperimentlərin izlənilməsi.
- Təlim prosesinin vizuallaşdırılması üçün TensorBoard.
- Strukturlaşdırılmış loglama və xəta idarəetməsi.
- Model qiymətləndirmə və müqayisə alətləri.
- ONNX və TorchScript formatlarına eksport imkanı.
- Unit və integration testləri.

Həmçinin CPU, CUDA və Apple Silicon MPS kimi müxtəlif hesablama mühitlərini nəzərə alan yaddaş idarəetmə mexanizmləri hazırladıq.

Bizim məqsədimiz sadəcə bir neyron şəbəkəsini öyrətmək deyildi. Gələcək tədqiqatlarda istifadə edilə biləcək təkrarlana bilən, idarəolunan və genişləndirilə bilən infrastruktur yaratmaq istəyirdik.

## 5. Nəticələr və faktiki olaraq əldə etdiklərimiz

Burada həyata keçirdiyimiz funksionallıqla eksperimentlər nəticəsində təsdiqlənmiş nəticələri bir-birindən ayırmaq vacibdir.

Dörd dataset-i və müxtəlif model arxitekturalarını dəstəkləyən infrastruktur hazırladıq.

Lakin faktiki eksperiment və model qiymətləndirmə işlərimiz Halfmile dataset-i üzərində cəmləşdi.

Ona görə də Brunswick, Lalor və Sudbury dataset-lərində təsdiqlənmiş first-break picking performansı əldə etdiyimizi iddia etməməliyik.

Əsas nailiyyətimiz daha geniş və əhatəli seysmik first-break picking sisteminin qurulması üçün ilkin texniki bazanın yaradılması oldu.

Məlumatların emalından model təliminə, eksperimentlərin izlənilməsindən qiymətləndirməyə və modellərin eksportuna qədər modul əsaslı pipeline hazırladıq.

Bundan əlavə, hesablama resurslarının məhdudiyyətlərini idarə etmək və eksperimentləri sistemli şəkildə aparmaq üçün mexanizmlər yaratdıq.

Beləliklə, layihəmiz həm maşın öyrənməsi implementasiyası, həm də gələcək seysmik tədqiqatlar üçün proqram mühəndisliyi bazasıdır.

## 6. Məhdudiyyətlər və gələcək işlər

Əlbəttə, layihəmizin müəyyən məhdudiyyətləri var.

Ən böyük məhdudiyyətlərimiz digər dataset-ləri düzgün araşdırmaq üçün kifayət qədər sahə üzrə ekspert biliklərinin və hesablama resurslarının olmamasıdır.

Həmçinin başa düşürük ki, texniki baxımdan işlək dərin öyrənmə pipeline-ı yaratmaq avtomatik olaraq elmi cəhətdən etibarlı seysmik proqnozlar əldə etmək demək deyil.

Gələcək mərhələdə seysmik sahə üzrə mütəxəssislərlə əməkdaşlıq etmək vacibdir.

Onların təcrübəsi bizə aşağıdakı məsələləri düzgün müəyyənləşdirməyə kömək edə bilər:

- Etiketsiz seysmik məlumatlarla necə davranmaq lazımdır?
- Hansı preprocessing üsulları faydalı seysmik informasiyanı qoruyur?
- First-break annotasiyalarını necə yoxlamaq olar?
- Konkret geoloji kontekst üçün hansı qiymətləndirmə metrikaları daha uyğundur?
- Dörd dataset-in hamısını əhatə edən eksperimentləri necə qurmaq lazımdır?

Müvafiq sahə bilikləri və hesablama resursları ilə mövcud infrastrukturu daha geniş eksperimentlər üçün inkişaf etdirmək mümkündür.

## 7. Yekun

Sonda qeyd etmək istəyirəm ki, layihəmizə tam həll olunmuş və istehsalat səviyyəsində təsdiqlənmiş seysmik first-break picking sistemi kimi deyil, ilkin fundamental iş və texniki baza kimi baxmaq daha doğrudur.

Biz modul əsaslı dərin öyrənmə pipeline-ı hazırladıq, müxtəlif model arxitekturalarını inteqrasiya etdik, eksperimentlərin izlənilməsi və yaddaş idarəetmə mexanizmlərini tətbiq etdik, həmçinin sistemli təlim və qiymətləndirmə prosesi qurduq.

Lakin etiketsiz məlumatlar, hesablama tələbləri və kifayət qədər sahə ekspertliyinin olmaması səbəbindən faktiki eksperimentlərimizi məqsədli şəkildə Halfmile dataset-i ilə məhdudlaşdırdıq.

Biz hesab edirik ki, elmi cəhətdən məsuliyyətli qərarlar qəbul etmək texniki implementasiya qədər vacibdir.

İlkin texniki bazanı yaratmışıq və bu işi daha da inkişaf etdirmək üçün seysmik tədqiqatçılar, geofiziklər və təcrübəli maşın öyrənməsi mütəxəssisləri ilə əməkdaşlığa açığıq.

Bizim əsas töhfəmiz seysmik first-break picking probleminin bütün aspektlərini həll etmək deyil, daha ciddi və əhatəli tədqiqatların aparılması üçün strukturlaşdırılmış və genişləndirilə bilən texniki baza yaratmaqdır.

Diqqətinizə görə təşəkkür edirəm.
