# Statement One
First Break Picking (FBP) — seysmik dalğanın yerin dərinliyindən qayıdaraq sensorlara (geofonlara) ilk dəfə çatdığı dəqiq anın tapılmasıdır. Təsəvvür edin ki, yerin səthində süni səs/zərbə dalğası yaradırsan və yerin altında müxtəlif süxur layları (qum, gil, əhəngdaşı, filiz) var. Dalğa aşağı gedir, laylardan qayıdır və səthdəki sensorlar bu titrəyişi yazır, qeydə alır. Sensorun qeyd etdiyi qrafikdə (seysmoqramda) ilk sakit xəttin ilk dəfə pozulduğu nöqtə "first break" (ilk qırılma/gəliş anı) adlanır.
FBP nə iş görür və nə üçün faydalıdır?
  Bu kiçik görünən nöqtənin tapılması bütün seysmik emalın təməlidir:
  Üst layların xəritəsini çıxarır (Statik korreksiya). Yəni yerin ən üst qatının (hava düşmüş/külək gətirdiyi qatın, qum və torpağın) yaratdığı vaxt gecikmələrini aradan qaldıraraq bütün sensor qeydlərini sanki eyni düz, sabit və sürəti məlum səviyyədə ölçülümüş kimi bərabərləşdirmə prosesidir.
Yerin ən üst qatı (külək gətirdiyi qum, torpaq, hava düşmüş qat) dalğanı yavaşladır və gecikdirir. İlk gəliş vaxtlarına baxaraq bu üst qatın qalınlığını və sürətini hesablamaq, sonra dərin laylardakı "səs-küyü" (gecikməni) düzəltmək olur. Düzgün FBP olmadan dərin layların şəkli bulanıq və səhv alınır.Süxur sürətlərini müəyyən edir: Dalğanın nə qədər tez çatması hansı laydan keçdiyini göstərir (bərk layda dalğa tez, boş/yumşaq layda gec gedir). Kəşfiyyat və mühəndislikdə qərar verir: Neft-qaz, filiz yataqları (bizim layihəndəki Brunswick, Halfmile, Lalor, Sudbury kimi) və ya tikinti sahəsinin geoloji quruluşunu analiz edərkən FBP ilk addımlardan biridir. Biz layihəmizdə bunu Deep Learning modeli olan U-Net ilə avtomatlaşdırdıq. Çünki əvvəllər geofiziklər bu nöqtələri əllə işarələyir və ya sadə enerji/amplituda qaydalarından (məsələn, "səs müəyyən həddi keçib gələndə") istifadə edirdilər. Amma praktikada bunun qarşısını alan ciddi çətinliklər var: 
  Məlumat həcmi çox böyükdür:
  Tək bir layihədə minlərlə "trace" (sensor xətti) və yüzlərlə-minlərlə zaman nümunəsi olur.
  Əllə işarələmək həm çox vaxt aparır, həm də insan yorulduqca səhvlər artır.
Səs-küy (noise) ilk gəlişi gizlədir:
  Külək, maşın, texnika səsi və ya zəif siqnal səbəbindən dalğanın "ilk tərpənişi" çox zəif ola bilir.
  Sadə qaydalar ya erkən səs-küyə, ya da gec, güclü dalğa gələndə tutur. 
Laylar və sahələr fərqlidir: 
  Hər yatağın geologiyası və siqnal xarakteri fərqli olur.
  Bizim yanaşmanda DL modeli olan U-Net ilə seqmentasiya edilir. Model dalğadan əvvəl və sonra ilk gəliş zolağına, bütün qonşu izlərə və ümumi şəklə birlikdə baxaraq zəif siqnalların içində belə ardıcıl xətti, daha dəqiq tuta bilir. Sürət və təkrarlanabilərlik mümkündür. Öyrədilmiş model, yeni məlumat gələndə saniyələr və ya dəqiqələr ərzində nəticə verir və eyni qayda ilə işləməyə davam edir. Bir cümlə ilə desək, FBP dalğanın yeraltından ilk nə vaxt gəldiyini tapır. Dərin öyrənmə ilə biz, qarşıya qoyulmuş problemi, səs-küy içində bilavasitə böyük həcmdə və sürətli şəkildə avtomatlaşdırır.
